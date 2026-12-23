// Project Maya - qwen4moe
//
// q4_dev_lane.cpp - the CPU lane of the GPU backend (q4_dev_lane.h; docs/qwen4moe/GPU_DESIGN.md sections 6.2, 5.3 and
// 5.4). The routed experts a GPU backend does not hold run here, with the canonical arithmetic of the GPU kernels:
// each output is one q4c_dot16 over a row decoded by q4::dequantize_row, and the activation between the two products
// is q4x_silu. No per-tensor scale is applied, because the routed-expert kernels (q4k_moe) apply none: a descriptor
// whose q4_wdesc::scale is not 1 is refused rather than computed to other bits. Each output row is one thread's work
// and nothing is summed across threads, so any pool, or none, gives the same bits.

#include "q4_dev_lane.h"

#include "cpu/q4_cpu.h"
#include "q4_canon.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

namespace {

// the widest row or expert FFN this lane takes, in values (a descriptor whose shapes were never checked)
constexpr int64_t k_max_width = INT64_C(1) << 24;

std::string num(int64_t v) {
    return std::to_string((long long) v);
}

// One weight row, decoded once into a thread's own buffer and dotted with each of T activation rows. The row is
// decoded by q4::dequantize_row (bit-exact with the GPU decoders, gpu/q4k_decode.h) and reduced by q4c_dot16 (the 16
// FMA chains and the 16-lane tree of 5.3), so the value is the one gpu/q4k_gemv.h and gpu/q4k_moe.h compute for it.
struct row_dots {
    std::vector<float> w;  // this thread's decode buffer, grown to the widest row it met

    // y[t] = row . x[t * xs ...], for t < T
    void run(uint32_t type, const uint8_t * row, int64_t k, const float * x, int64_t xs, int32_t T, float * y) {
        if ((int64_t) w.size() < k) {
            w.resize((size_t) k);
        }
        q4::dequantize_row(type, row, w.data(), k);
        for (int32_t t = 0; t < T; ++t) {
            y[t] = q4c_dot16(w.data(), x + (int64_t) t * xs, k);
        }
    }
};

// The rows of one matrix of one expert: the tensor's base (already the expert's slice) and its row layout.
struct matrix {
    const uint8_t * data      = nullptr;
    uint64_t        row_bytes = 0;
    uint32_t        type      = 0;
    int32_t         n_in      = 0, n_out = 0;

    const uint8_t * row(int32_t r) const { return data + (uint64_t) r * row_bytes; }
};

// Throws q4::error unless w serves n_out rows of n_in values, in the blocks of its type: the shape part of
// q4_lane_check. The message is not prefixed (q4_lane_check returns it, q4_lane_expert_rows prefixes it once).
void check_desc(const q4_wdesc & w, int32_t n_in, int32_t n_out, const char * what, int32_t n_expert) {
    // No per-tensor scale: the routed-expert kernels (q4k_moe) do not apply q4_wdesc::scale, while the GEMV path
    // applies it to an F8_E4M3 weight (q4k_mm_store). Nothing sets it on a routed expert today (q4_dev_weights attaches
    // no scale to an expert tensor, and the F8_E4M3 tensor of the files is the PLE table, whose scale the plan carries
    // separately); until q4k_moe applies it too, the lane refuses rather than compute other bits than the GPU.
    if (w.scale != 1.0f) {
        throw q4::error(std::string(what) + ": q4_wdesc::scale " + std::to_string(w.scale) +
                        " is not applied by the routed-expert kernels (q4k_moe)");
    }
    if (!q4::quant_can_dequantize(w.type) || q4::get_type_info(w.type) == nullptr) {
        throw q4::error(std::string(what) + ": type " + std::to_string(w.type) + " has no decoder");
    }
    if (w.n_in != n_in || w.n_out != n_out) {
        throw q4::error(std::string(what) + " is " + num(w.n_out) + " rows of " + num(w.n_in) + " values, wanted " +
                        num(n_out) + " of " + num(n_in));
    }
    // q4::row_bytes throws for a width that is not a whole number of blocks of the type
    const uint64_t want = q4::row_bytes(w.type, n_in);
    if (w.row_bytes != 0 && w.row_bytes != want) {
        throw q4::error(std::string(what) + ": row_bytes " + num((int64_t) w.row_bytes) + ", wanted " +
                        num((int64_t) want) + " for " + num(n_in) + " values of type " + std::to_string(w.type));
    }
    if (n_expert > 0 && w.expert_stride != 0) {
        if (w.experts != nullptr) {
            throw q4::error(std::string(what) + " has both a stride and an expert table");
        }
        if (w.expert_stride < want * (uint64_t) n_out) {
            throw q4::error(std::string(what) + ": expert_stride " + num((int64_t) w.expert_stride) +
                            " is below one expert's " + num((int64_t) (want * (uint64_t) n_out)) + " bytes");
        }
    }
}

matrix to_matrix(const q4_wdesc & w) {
    matrix m;
    m.data      = w.data;
    m.row_bytes = w.row_bytes != 0 ? w.row_bytes : q4::row_bytes(w.type, w.n_in);
    m.type      = w.type;
    m.n_in      = w.n_in;
    m.n_out     = w.n_out;
    return m;
}

// Q6_K rows on AVX2, the bits of row_dots: the same products and fused multiply-adds in the same order, the 16 lanes of
// q4c_dot16 side by side. In a row of whole 512-value groups lane l runs over the 32-value segments l, l + 16, ..., and
// a Q6_K block is eight such segments; so a block's codes are transposed to one 8-lane vector per place in the segment,
// and the activations once per call. (Not for other types or widths: row_dots.)
#if defined(__x86_64__) || defined(_M_X64)
#    define Q4_LANE_AVX2 1
#    if defined(__GNUC__) || defined(__clang__)
#        define Q4_LANE_TARGET __attribute__((target("avx2,fma,f16c")))
#    else
#        define Q4_LANE_TARGET
#    endif

bool q6k_avx2_takes(const q4_wdesc & w) {
    static const bool cpu = q4::cpu::runs_avx2(q4::cpu::features());
    return cpu && w.type == q4::T_Q6_K && w.n_in % 512 == 0;
}

// xt[g * 512 + e * 16 + l] = x[g * 512 + l * 32 + e]
void q6k_transpose_x(const float * x, int64_t k, float * xt) {
    for (int64_t g = 0; g < k; g += 512) {
        for (int e = 0; e < 32; ++e) {
            for (int l = 0; l < 16; ++l) {
                xt[g + e * 16 + l] = x[g + l * 32 + e];
            }
        }
    }
}

// One block: q[e * 8 + s] = the code of value e of segment s, less 32; sc[h * 8 + s] = d * the scale of its half h.
Q4_LANE_TARGET void q6k_block_avx2(const uint8_t * b, int8_t * q, float * sc) {
    const __m256i m4 = _mm256_set1_epi8(15), m2 = _mm256_set1_epi8(3), off = _mm256_set1_epi8(32);
    __m256i       r[8], a[8], c[8];
    for (int h = 0; h < 2; ++h) {
        const __m256i l0 = _mm256_loadu_si256((const __m256i *) (b + 64 * h));
        const __m256i l1 = _mm256_loadu_si256((const __m256i *) (b + 64 * h + 32));
        const __m256i qh = _mm256_loadu_si256((const __m256i *) (b + 128 + 32 * h));
        const __m256i hi[4] = {_mm256_and_si256(qh, m2), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m2),
                               _mm256_and_si256(_mm256_srli_epi16(qh, 4), m2),
                               _mm256_and_si256(_mm256_srli_epi16(qh, 6), m2)};
        const __m256i lo[4] = {_mm256_and_si256(l0, m4), _mm256_and_si256(l1, m4),
                               _mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                               _mm256_and_si256(_mm256_srli_epi16(l1, 4), m4)};
        for (int c4 = 0; c4 < 4; ++c4) {
            r[4 * h + c4] = _mm256_sub_epi8(_mm256_or_si256(lo[c4], _mm256_slli_epi16(hi[c4], 4)), off);
        }
    }
    for (int i = 0; i < 4; ++i) {
        a[i]     = _mm256_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        a[i + 4] = _mm256_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 2; ++i) {  // c[0..3]: values 0-7 (and 16-23) of the segments, c[4..7]: 8-15 (and 24-31)
        c[4 * i]     = _mm256_unpacklo_epi16(a[4 * i], a[4 * i + 1]);
        c[4 * i + 1] = _mm256_unpackhi_epi16(a[4 * i], a[4 * i + 1]);
        c[4 * i + 2] = _mm256_unpacklo_epi16(a[4 * i + 2], a[4 * i + 3]);
        c[4 * i + 3] = _mm256_unpackhi_epi16(a[4 * i + 2], a[4 * i + 3]);
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const __m256i v[2] = {_mm256_unpacklo_epi32(c[4 * i + j], c[4 * i + j + 2]),
                                  _mm256_unpackhi_epi32(c[4 * i + j], c[4 * i + j + 2])};
            for (int n = 0; n < 2; ++n) {
                const int e = 8 * i + 4 * j + 2 * n;
                _mm_storeu_si128((__m128i *) (q + 8 * e), _mm256_castsi256_si128(v[n]));
                _mm_storeu_si128((__m128i *) (q + 8 * (e + 16)), _mm256_extracti128_si256(v[n], 1));
            }
        }
    }
    uint16_t d16;
    std::memcpy(&d16, b + 208, 2);
    const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16)));
    for (int s = 0; s < 8; ++s) {
        sc[s]     = d * (float) (int8_t) b[192 + 2 * s];
        sc[8 + s] = d * (float) (int8_t) b[192 + 2 * s + 1];
    }
}

// y[t] = row . x_t for t < T, xt = the transposed activations, k values each
Q4_LANE_TARGET void q6k_row_avx2(const uint8_t * row, int64_t k, const float * xt, int32_t T, float * y,
                                 std::vector<int8_t> & q, std::vector<float> & sc) {
    const int64_t nb = k / 256;
    q.resize((size_t) k);
    sc.resize((size_t) nb * 16);
    for (int64_t b = 0; b < nb; ++b) {
        q6k_block_avx2(row + b * 210, q.data() + b * 256, sc.data() + b * 16);
    }
    for (int32_t t = 0; t < T; ++t) {
        const float * x  = xt + (int64_t) t * k;
        __m256        s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; b += 2, x += 512) {
            const int8_t * q0 = q.data() + b * 256;
            const float *  sb = sc.data() + b * 16;
            for (int h = 0; h < 2; ++h) {
                const __m256 d0 = _mm256_loadu_ps(sb + 8 * h), d1 = _mm256_loadu_ps(sb + 16 + 8 * h);
                for (int e = 16 * h; e < 16 * h + 16; ++e) {
                    const __m256 w0 = _mm256_cvtepi32_ps(
                        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (q0 + 8 * e))));
                    const __m256 w1 = _mm256_cvtepi32_ps(
                        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (q0 + 256 + 8 * e))));
                    s0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, w0), _mm256_loadu_ps(x + 16 * e), s0);
                    s1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, w1), _mm256_loadu_ps(x + 16 * e + 8), s1);
                }
            }
        }
        float acc[16];
        _mm256_storeu_ps(acc, s0);
        _mm256_storeu_ps(acc + 8, s1);
        y[t] = q4c_sum16(acc);
    }
}
#endif

}  // namespace

std::string q4_lane_check(const q4_lane_layer & l, int32_t n_expert) {
    if (l.n_ff <= 0) {
        return "the expert FFN width is " + num(l.n_ff);
    }
    if (l.down.data == nullptr) {
        return "no down rows";
    }
    const bool merged = l.gate_up.data != nullptr;
    if (!merged && (l.gate.data == nullptr || l.up.data == nullptr)) {
        return "no gate/up rows (merged gate_up, or both gate and up)";
    }
    const int64_t n_embd = l.down.n_out;
    if (n_embd <= 0) {
        return "the down matrix has " + num(n_embd) + " rows, so no output width";
    }
    if (n_embd > k_max_width || l.n_ff > k_max_width) {
        return "a width above " + num(k_max_width);
    }
    try {
        if (merged) {
            if (l.gate_up.n_out != 2 * l.n_ff) {
                return "merged gate_up has " + num(l.gate_up.n_out) + " rows, wanted 2 n_ff = " +
                       num(2 * (int64_t) l.n_ff);
            }
            check_desc(l.gate_up, (int32_t) n_embd, 2 * l.n_ff, "gate_up", n_expert);
        } else {
            check_desc(l.gate, (int32_t) n_embd, l.n_ff, "gate", n_expert);
            check_desc(l.up, (int32_t) n_embd, l.n_ff, "up", n_expert);
            if (l.gate.expert_stride != l.up.expert_stride) {
                return "gate and up stride their experts differently";
            }
        }
        check_desc(l.down, l.n_ff, (int32_t) n_embd, "down", n_expert);
    } catch (const q4::error & ex) {
        return ex.what();
    }
    return std::string();
}

void q4_lane_expert_rows(const q4_lane_layer & l, int32_t expert, const float * x, int64_t xs, int32_t T, float * d,
                         int64_t ds, q4::thread_pool * pool, int32_t n_expert) {
    // 1: the expert-stride checks too (they need a bound above zero), or the caller's own bound
    const std::string why = q4_lane_check(l, n_expert > 0 ? n_expert : 1);
    if (!why.empty()) {
        throw q4::error("q4_dev_lane: " + why);
    }
    if (T < 0) {
        throw q4::error("q4_dev_lane: T is " + num(T));
    }
    if (T == 0) {
        return;
    }
    if (x == nullptr || d == nullptr) {
        throw q4::error("q4_dev_lane: a null input or output");
    }
    if (expert < 0) {
        throw q4::error("q4_dev_lane: expert id " + num(expert));
    }
    if (n_expert > 0 && expert >= n_expert) {
        throw q4::error("q4_dev_lane: expert id " + num(expert) + " is not below n_expert " + num(n_expert));
    }
    if (ds < l.down.n_out) {
        throw q4::error("q4_dev_lane: the output rows are " + num(ds) + " values apart, " + num(l.down.n_out) +
                        " wide");
    }
    if (xs < l.down.n_out) {
        throw q4::error("q4_dev_lane: the input rows are " + num(xs) + " values apart, " + num(l.down.n_out) +
                        " wide");
    }

    // The expert's three matrices: a 3-D descriptor is sliced here (expert e at data + e * expert_stride), or the
    // caller already offset it (expert_stride == 0).
    auto at_expert = [expert](const q4_wdesc & w, q4_wdesc & into) -> const q4_wdesc & {
        if (w.expert_stride == 0) {
            return w;
        }
        into      = w;
        into.data = w.data + (uint64_t) expert * w.expert_stride;
        return into;
    };
    const bool      merged = l.gate_up.data != nullptr;
    q4_wdesc        gv, uv, dv;
    const q4_wdesc & W       = at_expert(merged ? l.gate_up : l.gate, gv);  // gate rows (merged: rows [0, n_ff))
    const q4_wdesc & U       = merged ? W : at_expert(l.up, uv);           // up rows (merged: rows [n_ff, 2 n_ff))
    const q4_wdesc & D       = at_expert(l.down, dv);
    const int64_t    n_embd  = D.n_out;
    const int64_t    n_ff    = l.n_ff;
    const int32_t    up_base = merged ? l.n_ff : 0;  // where an expert's up rows start in U
    const matrix     gm      = to_matrix(W);
    const matrix     um      = merged ? gm : to_matrix(U);
    const matrix     dm      = to_matrix(D);

    // The activation rows a[t][i] = silu(gate_i . x_t) * (up_i . x_t), one thread per column i. A column is written
    // only by its thread, and silu and the dots do not depend on the depth of a column, so the pool changes nothing.
    std::vector<float> act((size_t) T * (size_t) n_ff);
    auto               up_rows = [&](int64_t b, int64_t e) {
        row_dots           rd;
        std::vector<float> g((size_t) T), u((size_t) T);
        for (int64_t i = b; i < e; ++i) {
            rd.run(gm.type, gm.row((int32_t) i), gm.n_in, x, xs, T, g.data());
            rd.run(um.type, um.row((int32_t) (i + up_base)), um.n_in, x, xs, T, u.data());
            for (int32_t t = 0; t < T; ++t) {
                act[(size_t) t * (size_t) n_ff + (size_t) i] = q4x_silu(g[(size_t) t]) * u[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n_ff, up_rows, 1);
    } else {
        up_rows(0, n_ff);
    }

    // The down projection d[t][r] = down_r . a_t, one thread per output row r.
    auto down_rows = [&](int64_t b, int64_t e) {
        row_dots           rd;
        std::vector<float> v((size_t) T);
        for (int64_t r = b; r < e; ++r) {
            rd.run(dm.type, dm.row((int32_t) r), dm.n_in, act.data(), n_ff, T, v.data());
            for (int32_t t = 0; t < T; ++t) {
                d[(int64_t) t * ds + r] = v[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n_embd, down_rows, 1);
    } else {
        down_rows(0, n_embd);
    }
}

void q4_lane_matrix_rows(const q4_wdesc & w, int32_t r0, int32_t r1, const float * x, int64_t xs, int32_t T, float * y,
                         int64_t ys, q4::thread_pool * pool) {
    if (w.data == nullptr || x == nullptr || y == nullptr) {
        throw q4::error("q4_dev_lane: a null matrix, input or output");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || w.n_in > k_max_width || w.n_out > k_max_width) {
        throw q4::error("q4_dev_lane: a matrix of " + num(w.n_out) + " rows of " + num(w.n_in) + " values");
    }
    try {
        check_desc(w, w.n_in, w.n_out, "matrix", 0);
    } catch (const q4::error & ex) {
        throw q4::error(std::string("q4_dev_lane: ") + ex.what());
    }
    if (r0 < 0 || r1 < r0 || r1 > w.n_out || T < 0) {
        throw q4::error("q4_dev_lane: rows " + num(r0) + " to " + num(r1) + " of " + num(w.n_out) + ", T " + num(T));
    }
    if (xs < w.n_in || ys < w.n_out) {
        throw q4::error("q4_dev_lane: the rows are " + num(xs) + " and " + num(ys) + " values apart, " + num(w.n_in) +
                        " and " + num(w.n_out) + " wide");
    }
    if (T == 0 || r0 == r1) {
        return;
    }
    const matrix       m = to_matrix(w);
    std::vector<float> xt;  // the activations as q6k_row_avx2 reads them; empty: row_dots
#if defined(Q4_LANE_AVX2)
    if (q6k_avx2_takes(w)) {
        xt.resize((size_t) T * (size_t) m.n_in);
        for (int32_t t = 0; t < T; ++t) {
            q6k_transpose_x(x + (int64_t) t * xs, m.n_in, xt.data() + (int64_t) t * m.n_in);
        }
    }
#endif
    auto rows = [&](int64_t b, int64_t e) {
        row_dots            rd;
        std::vector<float>  v((size_t) T), sc;
        std::vector<int8_t> q;
        for (int64_t r = r0 + b; r < r0 + e; ++r) {
#if defined(Q4_LANE_AVX2)
            if (!xt.empty()) {
                q6k_row_avx2(m.row((int32_t) r), m.n_in, xt.data(), T, v.data(), q, sc);
            } else
#endif
            {
                rd.run(m.type, m.row((int32_t) r), m.n_in, x, xs, T, v.data());
            }
            for (int32_t t = 0; t < T; ++t) {
                y[(int64_t) t * ys + r] = v[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(r1 - r0, rows, 64);
    } else {
        rows(0, r1 - r0);
    }
}
