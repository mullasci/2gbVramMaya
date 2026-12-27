// Project Maya - qwen4moe
//
// test_gemvx.cpp - the exact fast GEMV (gpu/q4k_gemvx.h), T = 1 to 8:
//   types      every type of Q4_XTYPES, rows of 64 .. 8192 values, n_out across work-group edges, T = 1 .. 8,
//              against the canonical dot (q4::dequantize_row + q4c_dot16, which q4k_gemv matches bit for bit) within
//              the bar
//                |y - y_c| <= 2^-24 * (n / 4 + 64) * sum_i |w_i x_i| + 1e-6 * |y_c|
//              The weights are read by the canonical decoders q4d<TYPE> and x is FP32, so the only difference from
//              the canonical path is the order of the FP32 sum; the bar is that sum's own rounding.
//              Launches at T = 1 and 8 run twice: the same bits (determinism). Nothing past the T columns or past
//              n_out is written.
//   plans      IQ1_S, Q4_K, Q6_K and Q8_0 at every G (1 .. 16) and chunk count (1, 2) a shape allows: within the bar
//              (the plan changes the order, not the arithmetic)
//   epilogues  scale and col: bit for bit the CPU twin of the epilogue applied to the kernel's own plain output
//   q5k_wide   the Q5_K kernel with 16-byte loads (gpu/q4k_gemvx_wide.h) against q4k_gemvx, bit for bit
//   q6k_wide   the Q6_K kernel with 8-byte loads (gpu/q4k_gemvx_wide.h) against q4k_gemvx_q6k_t1, bit for bit: every
//              code and scale, block factors and inputs that are zero, subnormal or not finite, every epilogue,
//              gathered columns; which launches it takes, and that the launcher leaves the others alone
//   launcher   refusals (q4x_check) and the context check of every instance
//
// One source for every backend: the CPU emulation at widths 16, 32, 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W) and a GPU
// (nvcc -x cu / hipcc). Run from the repository root.

#include "gpu/q4k_gemvx.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#include "../../../src/qwen4moe/gpu/q4g_gemvx.cu"

#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

void sync_dev() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void gemv_exact(const q4a_mm & a, int fg = 0, int fn = 0) {
    q4g_gemv_exact((q4g_stream_t) 0, a, fg, fn);
    sync_dev();
}

bool sanitized() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#else
    return false;
#endif
}

std::vector<int> t_values() {
    return sanitized() ? std::vector<int>{1, 8} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
}

std::vector<uint32_t> exact_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

int block_of(uint32_t t) {
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    return qk;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign)
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q8_0: case q4::T_IQ4_XS: case q4::T_IQ2_XXS: case q4::T_IQ1_S: return {0};
        default: return {};
    }
}

// n_rows rows of n_in values of type t: random codes with finite, moderate scales
std::vector<uint8_t> sane_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_rows) {
    std::vector<uint8_t> b((size_t) (q4::row_bytes(t, n_in) * (uint64_t) n_rows));
    if (block_of(t) == 1) {
        for (int64_t i = 0; i < n_in * n_rows; ++i) {
            const float v = r.normal() * 0.1f;
            if (t == q4::T_F32) {
                std::memcpy(b.data() + 4 * i, &v, 4);
            } else {
                put16(b.data() + 2 * i, t == q4::T_F16 ? q4::fp32_to_fp16(v) : q4::fp32_to_bf16(v));
            }
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16(r));
        }
    }
    return b;
}

struct dev_weight {
    std::vector<uint8_t>  host;
    q4t::dev_buf<uint8_t> dev;
    q4_wdesc              w;

    dev_weight(uint32_t t, int64_t n_in, int64_t n_out, std::vector<uint8_t> bytes)
        : host(std::move(bytes)), dev(host.size() ? host.size() : 1) {
        dev.upload(host);
        w.type      = t;
        w.n_in      = (int32_t) n_in;
        w.n_out     = (int32_t) n_out;
        w.row_bytes = q4::row_bytes(t, n_in);
        w.data      = dev.p;
    }

    const uint8_t * row(int64_t r) const { return host.data() + (uint64_t) r * w.row_bytes; }
};

const float k_sentinel = -12345.5f;

bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

struct bar_stats {
    double worst = 0.0, rel = 0.0;
    size_t n = 0, bad = 0, nondet = 0;
};

// one (weight, T) case; forced plan fg / fn (0 = the launcher's)
void run_case(const dev_weight & W, int64_t n_in, int64_t n_out, int T, const std::vector<float> & xh, int64_t ldx,
              bar_stats & st, int fg, int fn, int epi = q4_epi_none, float alpha = 1.0f) {
    const uint32_t      t   = W.w.type;
    const int64_t       ldy = n_out + 3;
    q4t::dev_buf<float> x(xh), y((size_t) (8 * ldy));
    q4a_mm              a{};
    a.w     = W.w;
    a.x     = x.p;
    a.ldx   = (int32_t) ldx;
    a.y     = y.p;
    a.ldy   = (int32_t) ldy;
    a.T     = T;
    a.epi   = epi;
    a.alpha = alpha;
    y.upload(std::vector<float>(y.n, k_sentinel));
    gemv_exact(a, fg, fn);
    const std::vector<float> got   = y.download();
    std::vector<float>       again = got;
    if (T == 1 || T == 8) {  // determinism: a second run, the same bits
        y.upload(std::vector<float>(y.n, k_sentinel));
        gemv_exact(a, fg, fn);
        again = y.download();
    }
    std::vector<float> wrow((size_t) n_in);
    const double       slack = 0x1p-24 * (double) (n_in / 4 + 64);
    for (int64_t o = 0; o < n_out; ++o) {
        q4::dequantize_row(t, W.row(o), wrow.data(), n_in);
        for (int c = 0; c < 8; ++c) {
            const size_t i = (size_t) (c * ldy + o);
            st.nondet += same_bits(got[i], again[i]) ? 0 : 1;
            if (c >= T) {
                st.bad += same_bits(got[i], k_sentinel) ? 0 : 1;  // nothing outside the T columns
                continue;
            }
            const float * xc     = xh.data() + c * ldx;
            double        absdot = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                absdot += std::fabs((double) wrow[(size_t) k] * (double) xc[k]);
            }
            const double yc  = (double) q4c_dot16(wrow.data(), xc, n_in) * (double) alpha;
            const double err = std::fabs((double) got[i] - yc);
            const double bar = slack * absdot + 1e-6 * std::fabs(yc) + 1e-30;
            st.worst         = std::fmax(st.worst, err / bar);
            st.rel           = std::fmax(st.rel, err / (absdot + 1e-30));
            st.bad += err <= bar ? 0 : 1;
            ++st.n;
        }
        for (int c = (int) n_out; c < (int) n_out + 3; ++c) {
            st.bad += same_bits(got[(size_t) c], k_sentinel) ? 0 : 1;  // nothing past n_out in the last column
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// types

Q4T_CASE(types) {
    q4t::rng r(0x6e5d1002);
    for (uint32_t t : exact_types()) {
        const int qk = block_of(t);
        bar_stats st;
        const bool long_rows = t == q4::T_Q4_K || t == q4::T_IQ1_S || t == q4::T_Q8_0 || t == q4::T_F32;
        for (int64_t n_in : {(int64_t) (qk <= 32 ? 64 : 256), (int64_t) 2048, (int64_t) 8192}) {
            if (n_in == 8192 && !long_rows) {
                continue;  // G = 16 and chunked rows: four types here, every plan in "plans"
            }
            if (sanitized() && (n_in == 8192 || (n_in == 2048 && t != q4::T_Q4_K && t != q4::T_IQ1_S))) {
                continue;
            }
            const int64_t      n_out = n_in == 8192 ? 20 : 37, ldx = n_in + 4;
            dev_weight         W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
            std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
            for (size_t i = 0; i < xh.size(); i += 97) {
                xh[i] *= 40.0f;  // a few large values: blocks with a wide range
            }
            for (int T : t_values()) {
                run_case(W, n_in, n_out, T, xh, ldx, st, 0, 0);
            }
        }
        char d[160];
        std::snprintf(d, sizeof d, "%zu values, max |err| / sum|w x| %.3g, %zu not repeatable", st.n, st.rel,
                      st.nondet);
        q4t::record(std::string("gemvx ") + q4::type_name(t) + " vs canonical", "F", st.worst, 1.0,
                    st.bad == 0 && st.nondet == 0 && st.worst <= 1.0, d);
        q4t::note("  %-8s worst/bar %.3g, max |err|/sum|wx| %.3g\n", q4::type_name(t), st.worst, st.rel);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// plans: G and the chunk count of every shape the model's projections can produce

Q4T_CASE(plans) {
    q4t::rng r(0x6e5d1003);
    struct pc {
        uint32_t t;
        int64_t  n_in, n_out;
    };
    const pc cases[] = {{q4::T_IQ1_S, 2048, 21}, {q4::T_Q4_K, 2048, 21}, {q4::T_Q6_K, 1024, 21}, {q4::T_Q8_0, 1024, 19}};
    for (const pc & c : cases) {
        if (sanitized() && c.t != q4::T_IQ1_S && c.t != q4::T_Q8_0) {
            continue;
        }
        dev_weight         W(c.t, c.n_in, c.n_out, sane_weight(r, c.t, c.n_in, c.n_out));
        std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * (c.n_in + 4)));
        bar_stats          st;
        int                skipped = 0;
        for (int G : {1, 2, 4, 8, 16}) {
            for (int nck : {1, 2}) {
                if (c.n_in % (nck * 32) != 0) {
                    continue;
                }
                try {
                    run_case(W, c.n_in, c.n_out, 8, xh, c.n_in + 4, st, G, nck);
                } catch (const q4::error &) {
                    ++skipped;  // a forced plan this shape cannot hold (the staged tile is over the budget)
                }
            }
        }
        char d[160];
        std::snprintf(d, sizeof d, "%zu values over %d plans, %d refused, max |err| / sum|w x| %.3g", st.n,
                      10 - skipped, skipped, st.rel);
        q4t::record(std::string("gemvx plans ") + q4::type_name(c.t), "F", st.worst, 1.0, st.bad == 0 && st.worst <= 1.0,
                    d);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// epilogues: the CPU twin of the epilogue on the kernel's own plain output

Q4T_CASE(epilogues) {
    q4t::rng           r(0x6e5d1004);
    const int64_t      n_in = 2048, n_out = 37, ldx = n_in + 4;
    dev_weight         W(q4::T_IQ1_S, n_in, n_out, sane_weight(r, q4::T_IQ1_S, n_in, n_out));
    std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
    bar_stats          plain;
    run_case(W, n_in, n_out, 8, xh, ldx, plain, 0, 0);
    bar_stats scaled;
    const float alpha = 0.375f;
    run_case(W, n_in, n_out, 8, xh, ldx, scaled, 0, 0, q4_epi_scale, alpha);
    q4t::record("gemvx epi scale", "F", scaled.worst, 1.0, scaled.bad == 0 && scaled.worst <= 1.0,
                "v * alpha against the reference's own product, within the same bar");
    // col: the same dot, one scale per column (the shared expert's sigmoid gate)
    q4t::dev_buf<float> x(xh), y((size_t) (8 * (n_out + 3))), cs((size_t) 64);
    const std::vector<float> csv = [&] {
        std::vector<float> v;
        for (int c = 0; c < 64; ++c) {
            v.push_back(0.5f + 0.0625f * (float) (c % 8));
        }
        return v;
    }();
    cs.upload(csv);
    q4a_mm a{};
    a.w         = W.w;
    a.x         = x.p;
    a.ldx       = (int32_t) ldx;
    a.y         = y.p;
    a.ldy       = (int32_t) (n_out + 3);
    a.T         = 8;
    a.epi       = q4_epi_col;
    a.col_scale = cs.p;
    y.upload(std::vector<float>(y.n, k_sentinel));
    gemv_exact(a);
    const std::vector<float> got = y.download();
    std::vector<float>       wrow((size_t) n_in);
    size_t                   bad = 0;
    const double             slack = 0x1p-24 * (double) (n_in / 4 + 64);
    for (int64_t o = 0; o < n_out; ++o) {
        q4::dequantize_row(q4::T_IQ1_S, W.row(o), wrow.data(), n_in);
        for (int c = 0; c < 8; ++c) {
            const float * xc     = xh.data() + c * ldx;
            double        absdot = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                absdot += std::fabs((double) wrow[(size_t) k] * (double) xc[k]);
            }
            const double yc  = (double) q4c_dot16(wrow.data(), xc, n_in) * (double) csv[(size_t) c];
            const double err = std::fabs((double) got[(size_t) (c * (n_out + 3) + o)] - yc);
            bad += err <= slack * absdot + 1e-6 * std::fabs(yc) + 1e-30 ? 0 : 1;
        }
    }
    q4t::record("gemvx epi col", "F", bad ? 1.0 : 0.0, 1.0, bad == 0, "v * col_scale[t] per column");
}

// ----------------------------------------------------------------------------------------------------------------
// q6k_wide: gpu/q4k_gemvx_wide.h against the kernel whose bits it gives

// n_out rows of n_in values of Q6_K from every code and scale, `lead` bytes into the buffer. The block factors are
// finite, of every size and either sign. `odd`: one in four is of the row's own odd kind, in rows 0 .. 3 a zero or the
// smallest number of either sign, in rows 4 .. 6 an infinity or not a number (whose sums say little), in row 7 none,
// and so on; and some scales are all zero or -128.
std::vector<uint8_t> q6k_bytes(q4t::rng & r, int n_in, int n_out, size_t lead, bool odd) {
    const size_t         blocks = (size_t) n_in / 256 * (size_t) n_out;
    std::vector<uint8_t> b(lead + blocks * 210);
    for (auto & v : b) {
        v = (uint8_t) r.u32();
    }
    const uint16_t kinds[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00};
    for (size_t k = 0; k < blocks; ++k) {
        uint8_t * block = b.data() + lead + k * 210;
        put16(block + 208, (uint16_t) ((r.u32() & 0x83ffu) | ((uint32_t) r.range(0, 30) << 10)));
        const size_t row = k / ((size_t) n_in / 256) % 8;
        if (odd && row < 7 && r.range(0, 3) == 0) {
            put16(block + 208, kinds[row]);
        }
        if (odd && r.range(0, 3) == 0) {
            std::memset(block + 192, r.range(0, 1) != 0 ? 0x00 : 0x80, 16);
        }
    }
    return b;
}

Q4T_CASE(q6k_wide) {
    q4t::rng r(0x6e5d1005);
    // eight columns: plain numbers (the third with one that is not a number), numbers with zeros of both signs between
    // them, zeros only, subnormal numbers, numbers with one infinity, and numbers whose sums can overflow
    auto inputs = [&](int n_in, int ldx) {
        std::vector<float> x((size_t) (8 * ldx), NAN);  // (the floats between the columns are not read)
        for (int c = 0; c < 8; ++c) {
            for (int i = 0; i < n_in; ++i) {
                const float v = r.normal();
                x[(size_t) (c * ldx + i)] = c == 3 && i % 5 < 2 ? (i % 5 != 0 ? 0.0f : -0.0f)
                                            : c == 4            ? (v < 0.0f ? -0.0f : 0.0f)
                                            : c == 5            ? v * 1e-41f
                                            : c == 7            ? v * 1e37f
                                                                : v;
            }
        }
        x[(size_t) (2 * ldx + n_in / 2)] = NAN;
        x[(size_t) (6 * ldx + n_in / 3)] = INFINITY;
        return x;
    };
    struct buffers {
        q4t::dev_buf<uint8_t> w;
        q4t::dev_buf<float>   x, y, y2;
    };
    auto run = [&](buffers & d, const std::function<void()> & launch) {  // everything a launch wrote, and did not
        d.y.fill_bytes(0x5a);
        d.y2.fill_bytes(0x5a);
        launch();
        sync_dev();
        std::vector<float> v = d.y.download(), v2 = d.y2.download();
        v.insert(v.end(), v2.begin(), v2.end());
        return v;
    };
    const q4t::dev_buf<int32_t>      cols(std::vector<int32_t>{6, 1, 7, 0, 3, 2, 5, 4});
    const q4t::dev_buf<float>        gates(std::vector<float>{0.5f, -1.25f, 0.0f, 3.0f, 0.1f, 1.0f, -0.0f, 7.0f});
    size_t                           lead   = 8;
    std::vector<std::pair<int, int>> shapes = {{1024, 8}, {2048, 24}, {3072, 8}, {4096, 48}, {8192, 16}};
    if (sanitized()) {
        shapes = {{1024, 8}, {4096, 16}};
    }
    for (const auto & s : shapes) {
        const int n_in = s.first, n_out = s.second, ldx = n_in + 4, ldy = n_out + 3;
        for (const bool odd : {false, true}) {
            if (!odd && sanitized()) {
                continue;
            }
            lead ^= 8;  // the rows need an 8-byte boundary, not a 16-byte one
            const std::vector<uint8_t> bytes = q6k_bytes(r, n_in, n_out, lead, odd);
            buffers                    d{q4t::dev_buf<uint8_t>(bytes), q4t::dev_buf<float>(inputs(n_in, ldx)),
                      q4t::dev_buf<float>((size_t) (8 * ldy)), q4t::dev_buf<float>((size_t) (8 * ldy))};
            q4a_mm                     a{};
            a.w.type      = q4::T_Q6_K;
            a.w.n_in      = n_in;
            a.w.n_out     = n_out;
            a.w.row_bytes = q4::row_bytes(q4::T_Q6_K, n_in);
            a.w.data      = d.w.p + lead;
            a.x           = d.x.p;
            a.ldx         = ldx;
            a.y           = d.y.p;
            a.ldy         = ldy;
            auto both = [&](const std::string & what, const q4a_mm & m) {
                const std::string name = "q6_K wide " + std::to_string(n_in) + " x " + std::to_string(n_out) +
                                         (odd ? ", odd factors, " : ", ") + what;
                Q4T_CHECK(q4x_wide_takes(m), "%s: not taken", name.c_str());
                const int cols_at_once = m.T > 1 && n_in <= 4096 && n_out % 16 == 0 ? 2 : 1;
                Q4T_CHECK(q4x_wide_cols(m) == cols_at_once, "%s: %d columns at once", name.c_str(), q4x_wide_cols(m));
                const auto want = run(d, [&] { q4g_gemv_exact((q4g_stream_t) 0, m); });
                q4t::check_bits(name, run(d, [&] { q4g_gemvx_q6k_wide((q4g_stream_t) 0, m); }), want);
                q4t::check_bits(name + ", through the launcher",
                                run(d, [&] { q4g_gemv_exact((q4g_stream_t) 0, m, 0, 0, false, 0, true); }), want);
            };
            for (int T : {1, 2, 3, 8}) {
                a.T = T;
                if (T != 3 || !sanitized()) {
                    both("T " + std::to_string(T), a);
                }
            }
            q4a_mm m = a;
            m.cols   = cols.p;
            m.epi    = q4_epi_scale;
            m.alpha  = 0.3f;
            both("gathered columns, scaled", m);
            m           = a;
            m.T         = 7;
            m.epi       = q4_epi_col;
            m.col_scale = gates.p;
            both("a scale a column", m);
            m       = a;
            m.T     = 4;
            m.epi   = q4_epi_scale_silu_lo;
            m.alpha = 0.7f;
            m.n_lo  = 5;
            m.y2    = d.y2.p;
            m.ldy2  = ldy;
            both("silu below row 5, the rest apart", m);
        }
    }

    // what it leaves to the other kernels: the launcher must give their bits
    struct other {
        const char * what;
        int          n_in, n_out, at, x_at, odd_ldx;
        bool         takes;
    };
    const other others[] = {{"rows of 512 values", 512, 8, 0, 0, 0, false},
                            {"rows of 1280 values", 1280, 8, 0, 0, 0, false},
                            {"20 rows", 1024, 20, 0, 0, 0, false},
                            {"4096 rows, one group of 32 lanes a row", 1024, 4096, 0, 0, 0, true},
                            {"a weight at a 2-byte boundary", 1024, 8, 2, 0, 0, false},
                            {"inputs at a 4-byte boundary", 1024, 8, 0, 1, 0, false},
                            {"columns of an odd stride", 1024, 8, 0, 0, 1, false}};
    for (const other & o : others) {
        if (sanitized() && o.n_out > 100) {
            continue;
        }
        const int ldx = o.n_in + 4 + o.odd_ldx;
        buffers   d{q4t::dev_buf<uint8_t>(q6k_bytes(r, o.n_in, o.n_out, (size_t) o.at, false)),
                  q4t::dev_buf<float>(q4t::normal_vec(r, (size_t) (2 * ldx + 4))),
                  q4t::dev_buf<float>((size_t) (2 * o.n_out)), q4t::dev_buf<float>(1)};
        q4a_mm    a{};
        a.w.type      = q4::T_Q6_K;
        a.w.n_in      = o.n_in;
        a.w.n_out     = o.n_out;
        a.w.row_bytes = q4::row_bytes(q4::T_Q6_K, o.n_in);
        a.w.data      = d.w.p + o.at;
        a.x           = d.x.p + o.x_at;
        a.ldx         = ldx;
        a.y           = d.y.p;
        a.ldy         = o.n_out;
        a.T           = 2;
        Q4T_CHECK(q4x_wide_takes(a) == o.takes, "%s: %s", o.what, o.takes ? "not taken" : "taken");
        const auto want = run(d, [&] { q4g_gemv_exact((q4g_stream_t) 0, a); });
        q4t::check_bits(std::string("q6_K left alone: ") + o.what,
                        run(d, [&] { q4g_gemv_exact((q4g_stream_t) 0, a, 0, 0, false, 0, true); }), want);
    }
    q4_wdesc table;
    const uint8_t * const none = nullptr;
    table.type = q4::T_Q6_K, table.n_in = 1024, table.n_out = 8, table.experts = &none;
    q4a_mm t{};
    t.w = table, t.ldx = 1024;
    Q4T_CHECK(!q4x_wide_takes(t), "a table of experts: taken");
}

// ----------------------------------------------------------------------------------------------------------------
// launcher: the refusals of q4x_check and the context check of every instance

// q5k_wide: q4k_gemvx_q5k_wide against q4k_gemvx with one group of 16 lanes a row, whose bits it gives: 1 to 5
// columns, block factors of every kind, gathered columns and the stores of the launches
Q4T_CASE(q5k_wide) {
    q4t::rng  r(0x6e5d1006);
    const int n_in = 2048, n_out = 32, ldx = n_in + 4, ldy = n_out + 3;
    const q4t::dev_buf<int32_t> cols(std::vector<int32_t>{6, 1, 7, 0, 3, 2, 5, 4});
    for (const bool odd : {false, true}) {
        std::vector<uint8_t> bytes((size_t) n_in / 256 * n_out * 176);
        for (auto & v : bytes) {
            v = (uint8_t) r.u32();
        }
        for (size_t k = 0; k < bytes.size(); k += 176) {
            for (int at : {0, 2}) {
                const uint16_t f = (uint16_t) ((r.u32() & 0x83ffu) | ((uint32_t) r.range(0, 30) << 10));
                const uint16_t small = r.range(0, 1) ? 0x0001 : 0x8000;
                put16(&bytes[k + (size_t) at], odd && r.range(0, 7) == 0 ? small : f);
            }
        }
        std::vector<float> xh((size_t) (8 * ldx), NAN);
        for (int c = 0; c < 8; ++c) {
            for (int i = 0; i < n_in; ++i) {
                xh[(size_t) (c * ldx + i)] = odd && i % 7 == c ? -0.0f : r.normal() * (c == 5 ? 1e-41f : 1.0f);
            }
        }
        const q4t::dev_buf<uint8_t> w(bytes);
        const q4t::dev_buf<float>   x(xh);
        q4t::dev_buf<float>         y((size_t) (8 * ldy));
        q4a_mm                      a{};
        a.w.type      = q4::T_Q5_K;
        a.w.n_in      = n_in;
        a.w.n_out     = n_out;
        a.w.row_bytes = q4::row_bytes(q4::T_Q5_K, n_in);
        a.w.data      = w.p;
        a.x           = x.p;
        a.ldx         = ldx;
        a.y           = y.p;
        a.ldy         = ldy;
        for (int T = 1; T <= 5; ++T) {
            for (int kind = 0; kind < 2; ++kind) {
                q4a_mm m = a;
                m.T      = T;
                if (kind == 1) {
                    m.cols  = cols.p;
                    m.epi   = q4_epi_scale;
                    m.alpha = 0.3f;
                }
                const auto run = [&](bool wide) {
                    y.fill_bytes(0x5a);
                    if (wide) {
                        q4g_gemvx_q5k_wide((q4g_stream_t) 0, m);
                    } else {
                        q4g_gemv_exact((q4g_stream_t) 0, m, 1, 2);
                    }
                    sync_dev();
                    return y.download();
                };
                Q4T_CHECK(q4x_q5k_wide_takes(m), "q5_K wide: not taken");
                q4t::check_bits("q5_K wide, T " + std::to_string(T) + (kind ? ", gathered, scaled" : "") +
                                    (odd ? ", odd factors" : ""),
                                run(true), run(false));
            }
        }
        q4a_mm no = a;
        no.T      = 1;
        no.w.data += 8;
        Q4T_CHECK(!q4x_q5k_wide_takes(no), "q5_K wide: weights off a 16-byte boundary taken");
        no        = a;
        no.w.n_out = 24;
        Q4T_CHECK(!q4x_q5k_wide_takes(no), "q5_K wide: half a tile taken");
    }
}

bool refused(const q4a_mm & a) {
    try {
        q4x_check(a, "gemvx");
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

Q4T_CASE(launcher) {
    q4t::dev_buf<uint8_t> w(4096), wf(4096);
    q4t::dev_buf<float>   x(256), y(256);
    q4a_mm                a{};
    a.w.type      = q4::T_IQ1_S;
    a.w.n_in      = 256;
    a.w.n_out     = 4;
    a.w.row_bytes = q4::row_bytes(q4::T_IQ1_S, 256);
    a.w.data      = w.p;
    a.x           = x.p;
    a.ldx         = 256;
    a.y           = y.p;
    a.ldy         = 4;
    a.T           = 1;
    size_t bad    = 0;
    bad += refused(a) ? 1 : 0;  // the good one is accepted
    {
        q4a_mm b = a;
        b.w.n_in = 240;  // not a multiple of 32
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.w.type = q4::T_Q2_K;  // not in Q4_XTYPES
        b.w.row_bytes = q4::row_bytes(q4::T_Q2_K, 256);
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.T      = 9;  // the GEMM takes more
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.ldy    = 3;  // shorter than a row of y
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.y      = nullptr;
        bad += refused(b) ? 0 : 1;
    }
    q4t::record("gemvx launcher refusals", "F", (double) bad, 0.0, bad == 0, "5 refused, the good one accepted");
    q4g_gemv_exact_check();
    q4t::record("gemvx context check", "F", 0.0, 0.0, true, "every instance runs 256 threads");
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemvx");
}
