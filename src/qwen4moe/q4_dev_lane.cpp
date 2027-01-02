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
#include "q4_dev_lane_fitq.h"  // q4_lane_pool
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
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

// Q6_K rows on AVX2, the bits of row_dots. A block of 256 values is eight segments of 32, so in a row of whole
// 512-value groups lane l of q4c_dot16 runs over the 32-value segments l, l + 16, ...: two registers of eight lanes
// hold a row's chains, and each chain takes the same values in the same order. (Other types and widths: row_dots.)
//
// What makes it fast (Xeon E5-2640 v4, ten cores, 217,000 rows of 2048 values: 8.4 ms, where one row at a time took
// 13.3 and reading the rows alone takes 6.4):
//   - four rows side by side, so that the eight chains do not wait for each other's additions;
//   - no conversion from integer to float: 0x4200 | 2 u in the high half of a word is the float f = 32 + u / 2 for a
//     code u of 0 .. 63, and the weight s (u - 32), s the scale of the value's half segment, is 2 s f - 96 s. Both
//     factors and the weight are exact (at most 23 significant bits), so one fused operation gives the weight itself;
//   - the rows ahead are asked for in small portions throughout. Asked for in one go, or left to the hardware, which
//     does not follow four rows at a time, they make a thread wait for memory and compute by turns.
// Two inputs at once, a token and a draft to verify, share the weights (q6k_pair_avx2).
#if defined(__x86_64__) || defined(_M_X64)
#    define Q4_LANE_AVX2 1
#    if defined(__GNUC__) || defined(__clang__)
#        define Q4_LANE_TARGET __attribute__((target("avx2,fma,f16c")))
#        define Q4_LANE_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) inline
#    else
#        define Q4_LANE_TARGET
#        define Q4_LANE_INLINE __forceinline
#    endif

// the first 32-byte boundary in v, which has room for eight values more than are used
float * aligned32(std::vector<float> & v) {
    return v.data() + (32 - (uintptr_t) v.data() % 32) % 32 / sizeof(float);
}

bool q6k_avx2_takes(const q4_wdesc & w) {
    static const bool cpu = q4::cpu::runs_avx2(q4::cpu::features());
    return cpu && w.type == q4::T_Q6_K && w.n_in % 512 == 0;
}

// The activations in the order q6k_rows_avx2 reads them: per group of 512 values and per two places of the segments,
// lanes 0-7 at the first place and at the second, then lanes 8-15.
void q6k_order_x(const float * x, int64_t k, float * to) {
    for (int64_t g = 0; g < k; g += 512) {
        for (int p = 0; p < 32; p += 2) {
            for (int l0 = 0; l0 < 16; l0 += 8) {
                for (int e = p; e < p + 2; ++e) {
                    for (int l = l0; l < l0 + 8; ++l) {
                        *to++ = x[g + l * 32 + e];
                    }
                }
            }
        }
    }
}

// a block of 256 values: its eight segments are eight lanes
struct alignas(32) q6k_block {
    __m256i codes[2][4];  // places 16 h + 4 j ..: a byte 2 u each, the lanes' first two places, then their next two
    __m256  two_s[2];     // places 16 h .. 16 h + 15: 2 s
    __m256  off[2];       // 96 s
};

Q4_LANE_INLINE __m256i q6k_join(const uint8_t * lo, const uint8_t * hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) lo)),
                                   _mm_loadu_si128((const __m128i *) hi), 1);
}

Q4_LANE_INLINE __m256 q6k_scales(__m256 two_d, __m128i sc) {
    return _mm256_mul_ps(two_d, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(sc)));
}

// places 16 h .. 16 h + 15 of a block
Q4_LANE_INLINE void q6k_decode_half(const uint8_t * b, int h, q6k_block & to) {
    // 2 u: bits 1-4 from the low plane, bits 5-6 from the high one
    const __m256i lo4 = _mm256_set1_epi8(0x1e), hi2 = _mm256_set1_epi8(0x60);
    const __m256i l0 = q6k_join(b + 16 * h, b + 64 + 16 * h);  // segments 0 and 2 | 4 and 6
    const __m256i l1 = q6k_join(b + 32 + 16 * h, b + 96 + 16 * h);
    const __m256i hp = q6k_join(b + 128 + 16 * h, b + 160 + 16 * h);
    const __m256i s0 = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(l0, l0), lo4),
                                       _mm256_and_si256(_mm256_slli_epi16(hp, 5), hi2));
    const __m256i s1 = _mm256_or_si256(_mm256_and_si256(_mm256_add_epi8(l1, l1), lo4),
                                       _mm256_and_si256(_mm256_slli_epi16(hp, 3), hi2));
    const __m256i s2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 3), lo4),
                                       _mm256_and_si256(_mm256_add_epi8(hp, hp), hi2));
    const __m256i s3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 3), lo4),
                                       _mm256_and_si256(_mm256_srli_epi16(hp, 1), hi2));
    const __m256i a0 = _mm256_unpacklo_epi16(s0, s1), a1 = _mm256_unpackhi_epi16(s0, s1);
    const __m256i a2 = _mm256_unpacklo_epi16(s2, s3), a3 = _mm256_unpackhi_epi16(s2, s3);
    to.codes[h][0]   = _mm256_unpacklo_epi32(a0, a2);
    to.codes[h][1]   = _mm256_unpackhi_epi32(a0, a2);
    to.codes[h][2]   = _mm256_unpacklo_epi32(a1, a3);
    to.codes[h][3]   = _mm256_unpackhi_epi32(a1, a3);
}

Q4_LANE_INLINE void q6k_decode_avx2(const uint8_t * b, q6k_block & to) {
    uint16_t d16;
    std::memcpy(&d16, b + 208, 2);
    const __m128  d     = _mm_cvtph_ps(_mm_cvtsi32_si128(d16));
    const __m256  two_d = _mm256_broadcastss_ps(_mm_add_ss(d, d)), c48 = _mm256_set1_ps(48.0f);
    const __m128i sc    = _mm_loadu_si128((const __m128i *) (b + 192));  // two a segment, one a half
    to.two_s[0]         = q6k_scales(two_d, _mm_srai_epi16(_mm_slli_epi16(sc, 8), 8));
    to.two_s[1]         = q6k_scales(two_d, _mm_srai_epi16(sc, 8));
    to.off[0]           = _mm256_mul_ps(to.two_s[0], c48);
    to.off[1]           = _mm256_mul_ps(to.two_s[1], c48);
    q6k_decode_half(b, 0, to);
    q6k_decode_half(b, 1, to);
}

Q4_LANE_INLINE void q6k_ask(uintptr_t & at) {
    _mm_prefetch((const char *) at, _MM_HINT_T0);
    at += 64;
}

// q4c_sum16 of v[0 .. 7] = lo, v[8 .. 15] = hi: the same additions
Q4_LANE_INLINE float q6k_sum16(__m256 lo, __m256 hi) {
    const __m256 a = _mm256_add_ps(lo, hi);
    const __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
}

constexpr int q6k_rows = 4;  // rows side by side

// One group of 512 values of the four rows with one input: chain[2 r] and chain[2 r + 1] are lanes 0-7 and 8-15 of row
// r. ASK: a line of the rows ahead is asked for at every step.
template <bool ASK>
Q4_LANE_INLINE void q6k_group_avx2(const q6k_block (&w)[q6k_rows][2], const float * x, __m256 * chain,
                                   uintptr_t & ahead) {
    const __m256i c42 = _mm256_set1_epi8(0x42), top = _mm256_set1_epi32((int) 0xffff0000u);
    __m256        a0 = chain[0], b0 = chain[1], a1 = chain[2], b1 = chain[3];
    __m256        a2 = chain[4], b2 = chain[5], a3 = chain[6], b3 = chain[7];
// two places of the eight lanes of block B of row R: ACC = fma(weight, x, ACC) for the first, then for the second
#    define Q4_LANE_PLACES(ACC, R, B, UNPACK)                                                     \
        {                                                                                         \
            const __m256i c  = UNPACK(_mm256_load_si256(&w[R][B].codes[h][j]), c42);              \
            const __m256  s2 = w[R][B].two_s[h];                                                  \
            const __m256  f0 = _mm256_castsi256_ps(_mm256_slli_epi32(c, 16));                     \
            const __m256  f1 = _mm256_castsi256_ps(_mm256_and_si256(c, top));                     \
            ACC              = _mm256_fmadd_ps(_mm256_fmsub_ps(f0, s2, w[R][B].off[h]), x0, ACC); \
            ACC              = _mm256_fmadd_ps(_mm256_fmsub_ps(f1, s2, w[R][B].off[h]), x1, ACC); \
        }
#    define Q4_LANE_STEP(UNPACK)                                                   \
        if constexpr (ASK) {                                                       \
            q6k_ask(ahead);                                                        \
        }                                                                          \
        {                                                                          \
            const __m256 x0 = _mm256_load_ps(x), x1 = _mm256_load_ps(x + 8);       \
            Q4_LANE_PLACES(a0, 0, 0, UNPACK)                                       \
            Q4_LANE_PLACES(a1, 1, 0, UNPACK)                                       \
            Q4_LANE_PLACES(a2, 2, 0, UNPACK)                                       \
            Q4_LANE_PLACES(a3, 3, 0, UNPACK)                                       \
        }                                                                          \
        {                                                                          \
            const __m256 x0 = _mm256_load_ps(x + 16), x1 = _mm256_load_ps(x + 24); \
            Q4_LANE_PLACES(b0, 0, 1, UNPACK)                                       \
            Q4_LANE_PLACES(b1, 1, 1, UNPACK)                                       \
            Q4_LANE_PLACES(b2, 2, 1, UNPACK)                                       \
            Q4_LANE_PLACES(b3, 3, 1, UNPACK)                                       \
        }                                                                          \
        x += 32;
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            Q4_LANE_STEP(_mm256_unpacklo_epi8)
            Q4_LANE_STEP(_mm256_unpackhi_epi8)
        }
    }
#    undef Q4_LANE_STEP
#    undef Q4_LANE_PLACES
    chain[0] = a0, chain[1] = b0, chain[2] = a1, chain[3] = b1;
    chain[4] = a2, chain[5] = b2, chain[6] = a3, chain[7] = b3;
}

// The same for two inputs, x and x + k: the weights, most of the work, are made once. Rows R and R + 1 only, so that
// the chains of both inputs have registers: chain[2 r] and chain[2 r + 1] are the first input's, chain[8 + ..] the
// second's. A line of the rows ahead is asked for at every other step: two such calls make a group.
template <int R>
Q4_LANE_INLINE void q6k_pair_avx2(const q6k_block (&w)[q6k_rows][2], const float * x, int64_t k, __m256 * chain,
                                  uintptr_t & ahead) {
    const __m256i  c42 = _mm256_set1_epi8(0x42), top = _mm256_set1_epi32((int) 0xffff0000u);
    __m256 * const c0 = chain + 2 * R, * const c1 = c0 + 8;
    __m256         a0 = c0[0], b0 = c0[1], a1 = c0[2], b1 = c0[3];  // the first input's
    __m256         d0 = c1[0], e0 = c1[1], d1 = c1[2], e1 = c1[3];  // the second's
// two places of the eight lanes of block B of row ROW, whose inputs lie at `at`: P for the first input, S for the other
#    define Q4_LANE_PLACES(P, S, ROW, B, UNPACK)                                                        \
        {                                                                                               \
            const float * at = x + 16 * B;                                                              \
            const __m256i c  = UNPACK(_mm256_load_si256(&w[ROW][B].codes[h][j]), c42);                  \
            const __m256  s2 = w[ROW][B].two_s[h], off = w[ROW][B].off[h];                              \
            const __m256  w0 = _mm256_fmsub_ps(_mm256_castsi256_ps(_mm256_slli_epi32(c, 16)), s2, off); \
            const __m256  w1 = _mm256_fmsub_ps(_mm256_castsi256_ps(_mm256_and_si256(c, top)), s2, off); \
            P                = _mm256_fmadd_ps(w0, _mm256_load_ps(at), P);                              \
            S                = _mm256_fmadd_ps(w0, _mm256_load_ps(at + k), S);                          \
            P                = _mm256_fmadd_ps(w1, _mm256_load_ps(at + 8), P);                          \
            S                = _mm256_fmadd_ps(w1, _mm256_load_ps(at + k + 8), S);                      \
        }
#    define Q4_LANE_STEP(UNPACK)                   \
        Q4_LANE_PLACES(a0, d0, R, 0, UNPACK)       \
        Q4_LANE_PLACES(a1, d1, R + 1, 0, UNPACK)   \
        Q4_LANE_PLACES(b0, e0, R, 1, UNPACK)       \
        Q4_LANE_PLACES(b1, e1, R + 1, 1, UNPACK)   \
        x += 32;
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 4; ++j) {
            q6k_ask(ahead);
            Q4_LANE_STEP(_mm256_unpacklo_epi8)
            Q4_LANE_STEP(_mm256_unpackhi_epi8)
        }
    }
#    undef Q4_LANE_STEP
#    undef Q4_LANE_PLACES
    c0[0] = a0, c0[1] = b0, c0[2] = a1, c0[3] = b1;
    c1[0] = d0, c1[1] = e0, c1[2] = d1, c1[3] = e1;
}

// dot[t * 4 + r] = row r . x_t for the four rows and t < T, k values a row; xt: the activations as q6k_order_x leaves
// them, 32-byte aligned; chains: room for 8 T registers. What follows the rows in memory is asked for ahead.
Q4_LANE_TARGET void q6k_rows_avx2(const uint8_t * const (&row)[q6k_rows], int64_t k, const float * xt, int32_t T,
                                  __m256 * chains, float * dot) {
    alignas(64) q6k_block w[q6k_rows][2];
    uintptr_t             ahead = ((uintptr_t) row[q6k_rows - 1] + (uintptr_t) (k / 256 * 210)) & ~(uintptr_t) 63;
    for (int32_t i = 0; i < 8 * T; ++i) {
        chains[i] = _mm256_setzero_ps();
    }
    for (int64_t g = 0; g < k / 512; ++g) {  // 1680 bytes of the four rows: 28 lines asked for
        for (int r = 0; r < q6k_rows; ++r) {
            q6k_ask(ahead);
            q6k_ask(ahead);
            q6k_ask(ahead);
            q6k_decode_avx2(row[r] + 420 * g, w[r][0]);
            q6k_decode_avx2(row[r] + 420 * g + 210, w[r][1]);
        }
        int32_t t = 0;
        if (T >= 2) {
            q6k_pair_avx2<0>(w, xt + 512 * g, k, chains, ahead);
            q6k_pair_avx2<2>(w, xt + 512 * g, k, chains, ahead);
            t = 2;
        } else {
            q6k_group_avx2<true>(w, xt + 512 * g, chains, ahead);
            t = 1;
        }
        for (; t < T; ++t) {
            q6k_group_avx2<false>(w, xt + (int64_t) t * k + 512 * g, chains + 8 * t, ahead);
        }
    }
    for (int32_t t = 0; t < T; ++t) {
        for (int r = 0; r < q6k_rows; ++r) {
            dot[t * q6k_rows + r] = q6k_sum16(chains[8 * t + 2 * r], chains[8 * t + 2 * r + 1]);
        }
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

// q4_lane_matrix_rows on so many threads: on_threads(fn) calls fn once on each of them
static void matrix_rows(const q4_wdesc & w, int32_t r0, int32_t r1, const float * x, int64_t xs, int32_t T, float * y,
                        int64_t ys, int64_t threads, const std::function<bool()> & between,
                        const std::function<void(int32_t, int32_t)> &              computed,
                        const std::function<void(const std::function<void()> &)> & on_threads) {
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
    const matrix m   = to_matrix(w);
    auto         one = [&](row_dots & rd, std::vector<float> & v, int64_t r) {
        v.resize((size_t) T);
        rd.run(m.type, m.row((int32_t) r), m.n_in, x, xs, T, v.data());
        for (int32_t t = 0; t < T; ++t) {
            y[(int64_t) t * ys + r] = v[(size_t) t];
        }
    };
    std::function<void(int64_t, int64_t)> rows = [&](int64_t b, int64_t e) {  // rows b to e
        row_dots           rd;
        std::vector<float> v;
        for (int64_t r = b; r < e; ++r) {
            one(rd, v, r);
        }
    };
#if defined(Q4_LANE_AVX2)
    std::vector<float> ordered;
    if (q6k_avx2_takes(w)) {
        ordered.resize((size_t) T * (size_t) m.n_in + 8);
        float * const xt = aligned32(ordered);
        for (int32_t t = 0; t < T; ++t) {
            q6k_order_x(x + (int64_t) t * xs, m.n_in, xt + (int64_t) t * m.n_in);
        }
        rows = [&, xt](int64_t b, int64_t e) {
            row_dots           rd;
            std::vector<float> v, dot((size_t) T * q6k_rows), room((size_t) T * 64 + 8);
            __m256 * const     chains = reinterpret_cast<__m256 *>(aligned32(room));
            for (int64_t r = b; r < e; r += q6k_rows) {
                const int64_t   n = std::min<int64_t>(q6k_rows, e - r);
                const uint8_t * p[q6k_rows];
                for (int64_t i = 0; i < q6k_rows; ++i) {  // (fewer than four left: the last one again)
                    p[i] = m.row((int32_t) (r + std::min(i, n - 1)));
                }
                q6k_rows_avx2(p, m.n_in, xt, T, chains, dot.data());
                for (int64_t i = 0; i < n; ++i) {
                    bool plain = true;
                    for (int32_t t = 0; t < T; ++t) {
                        const float d = dot[(size_t) (t * q6k_rows + i)];
                        y[(int64_t) t * ys + r + i] = d;
                        plain = plain && std::fabs(d) > 0.0f && std::fabs(d) < std::numeric_limits<float>::infinity();
                    }
                    if (!plain) {  // a scale or an input that is not finite, or a zero's sign: row_dots has the bits
                        one(rd, v, r + i);
                    }
                }
            }
        };
    }
#endif
    const int64_t n        = r1 - r0;
    const auto    share_of = [&](int64_t b, int64_t e) {
        rows(b, e);
        if (computed) {
            computed((int32_t) b, (int32_t) e);
        }
    };
    if (threads == 1 && !between) {
        share_of(r0, r1);
        return;
    }
    // Shares of up to 512 rows, taken by whoever is free: large enough that the rows asked for ahead at the end of one
    // do not matter, small enough that no thread is left with much when the others are done. The calling thread takes
    // small ones while it still has `between` to look after.
    const int64_t               share = std::max<int64_t>(64, std::min<int64_t>(512, n / (4 * threads) / 4 * 4));
    const std::thread::id       caller = std::this_thread::get_id();
    std::atomic<int64_t>        next{0};
    bool                        looks = (bool) between;  // (the calling thread's alone)
    const std::function<void()> work  = [&] {
        const bool mine = std::this_thread::get_id() == caller;
        for (;;) {
            if (mine && looks) {
                looks = !between();
            }
            const int64_t k = mine && looks ? 64 : share;
            const int64_t s = next.fetch_add(k);
            if (s >= n) {
                return;
            }
            share_of(r0 + s, r0 + std::min(n, s + k));
        }
    };
    if (threads == 1) {
        work();
    } else {
        on_threads(work);
    }
}

void q4_lane_matrix_rows(const q4_wdesc & w, int32_t r0, int32_t r1, const float * x, int64_t xs, int32_t T, float * y,
                         int64_t ys, q4::thread_pool * pool, const std::function<bool()> & between,
                         const std::function<void(int32_t, int32_t)> & computed) {
    const int64_t threads = pool != nullptr ? pool->size() : 1;
    matrix_rows(w, r0, r1, x, xs, T, y, ys, threads, between, computed, [&](const std::function<void()> & fn) {
        pool->parallel_for(threads, [&](int64_t b, int64_t e) {
            for (; b < e; ++b) {
                fn();
            }
        });
    });
}

void q4_lane_matrix_rows(const q4_wdesc & w, int32_t r0, int32_t r1, const float * x, int64_t xs, int32_t T, float * y,
                         int64_t ys, q4_lane_pool & pool, const std::function<bool()> & between,
                         const std::function<void(int32_t, int32_t)> & computed) {
    matrix_rows(w, r0, r1, x, xs, T, y, ys, pool.size(), between, computed, [&](const std::function<void()> & fn) {
        pool.run(pool.size(), [&](int64_t) { fn(); });
    });
}
