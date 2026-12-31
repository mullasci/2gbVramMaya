// Project Maya - qwen4moe
//
// test_dec_q8_wide.cpp - the decode GEMV of a Q8_0 weight with 8-byte loads (gpu/q4k_dec_q8_wide.h):
//   codes       its two ways to read an int8 out of a word, for every 16 bits and with others above them
//   same_bits   against q4k_dec_q8_0 (gpu/q4k_dec_mm.h), bit for bit: rows of 1024 to 8192 values, fewer rows than
//               work-groups up to more than they take at a time, 1 to 8 columns, every code, block factors and inputs
//               that are zero, subnormal or not finite, every epilogue; nothing else is written
//   launcher    q4g_dec_mm runs this kernel only when it is given work-groups to share the rows among, and only for a
//               launch the kernel can take; the bits are q4k_dec_q8_0's either way; the context check
// and the shared expert's products of Q5_K weights with 16-byte loads (gpu/q4k_dec_q5_wide.h):
//   q5_down     against q4k_dec_q5k: rows of 512 values, as above
//   q5_pair     against q4k_shexp_gu_swiglu_q5k: gate, up and SwiGLU, rows of 2048 values
//   q5_launcher which launches run it
// and the router's products of BF16 weights that are F32 in the file (q4_wdesc::f32_order):
//   f32_order   the bits of the F32 products, alone and with the shared expert's gate in one launch
//
// One source for every backend: the CPU emulation at widths 16, 32, 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W) and a GPU
// (nvcc -x cu / hipcc). Run from the repository root.

#include "gpu/q4k_dec_q8_wide.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#include "../../../src/qwen4moe/gpu/q4g_dec_mm.cu"

#include "q4_gguf.h"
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

bool sanitized() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#else
    return false;
#endif
}

// n_out rows of n_in values from every code, `lead` bytes into the buffer. The block factors are finite, of every size
// and either sign. `odd`: one in four is of the row's own odd kind, in rows 0 .. 3 a zero or the smallest number of
// either sign, in rows 4 .. 6 an infinity or not a number (whose sums say little), in row 7 none, and so on; and the
// codes of some blocks are all -128, all 127 or all zero.
std::vector<uint8_t> q8_bytes(q4t::rng & r, int n_in, int n_out, size_t lead, bool odd) {
    const size_t         per = (size_t) n_in / 32, blocks = per * (size_t) n_out;
    std::vector<uint8_t> b(lead + blocks * 34);
    for (auto & v : b) {
        v = (uint8_t) r.u32();
    }
    const uint16_t kinds[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00};
    const uint8_t  codes[] = {0x80, 0x7f, 0x00};
    for (size_t k = 0; k < blocks; ++k) {
        uint8_t *    block = b.data() + lead + k * 34;
        const size_t row   = k / per % 8;
        uint16_t     d     = (uint16_t) ((r.u32() & 0x83ffu) | ((uint32_t) r.range(0, 30) << 10));
        if (odd && row < 7 && r.range(0, 3) == 0) {
            d = kinds[row];
        }
        std::memcpy(block, &d, 2);
        if (odd && r.range(0, 3) == 0) {
            std::memset(block + 2, codes[r.range(0, 2)], 32);
        }
    }
    return b;
}

// eight columns: plain numbers (the third with one that is not a number), numbers with zeros of both signs between
// them, zeros only, subnormal numbers, numbers with one infinity, and numbers whose sums can overflow
std::vector<float> inputs(q4t::rng & r, int n_in, int ldx) {
    std::vector<float> x((size_t) (8 * ldx), NAN);  // (the floats between the columns are not read)
    for (int c = 0; c < 8; ++c) {
        for (int i = 0; i < n_in; ++i) {
            const float v = r.normal();
            x[(size_t) (c * ldx + i)] = c == 3 && i % 5 < 2 ? (i % 5 != 0 ? 0.0f : -0.0f)
                                        : c == 4            ? (v < 0.0f ? -0.0f : 0.0f)
                                        : c == 5            ? v * 1e-41f
                                        : c == 7            ? v * 1e36f
                                                            : v;
        }
    }
    x[(size_t) (2 * ldx + n_in / 2)] = NAN;
    x[(size_t) (6 * ldx + n_in / 3)] = INFINITY;
    return x;
}

struct buffers {
    q4t::dev_buf<uint8_t> w;
    q4t::dev_buf<float>   x, y, y2;
};

// everything a launch wrote, and did not
std::vector<float> run(buffers & d, const std::function<void()> & launch) {
    d.y.fill_bytes(0x5a);
    d.y2.fill_bytes(0x5a);
    launch();
    sync_dev();
    std::vector<float>       v  = d.y.download();
    const std::vector<float> v2 = d.y2.download();
    v.insert(v.end(), v2.begin(), v2.end());
    return v;
}

q4a_mm product(const buffers & d, int n_in, int n_out, size_t lead, int ldx, int ldy) {
    q4a_mm a{};
    a.w.type      = q4::T_Q8_0;
    a.w.n_in      = n_in;
    a.w.n_out     = n_out;
    a.w.row_bytes = q4::row_bytes(q4::T_Q8_0, n_in);
    a.w.data      = d.w.p + lead;
    a.x           = d.x.p;
    a.ldx         = ldx;
    a.y           = d.y.p;
    a.ldy         = ldy;
    a.T           = 1;
    return a;
}

#if defined(Q4_GPU_EMU)  // (elsewhere they are device code)
Q4T_CASE(codes) {
    size_t bad = 0;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        for (const uint32_t above : {0x00000000u, 0xffff0000u, 0x5aa50000u}) {
            const float first = q4d_i8_first(above | h), second = q4d_i8_second(above | h);
            bad += q4x_u32(first) != q4x_u32((float) (int) (int8_t) (h & 0xffu)) ? 1 : 0;
            bad += q4x_u32(second) != q4x_u32((float) (int) (int8_t) (h >> 8)) ? 1 : 0;
        }
    }
    q4t::record("dec q8_0 wide, codes", "B", (double) bad, 0.0, bad == 0, "every 16 bits, both halves");
}
#endif

Q4T_CASE(same_bits) {
    q4t::rng r(0x71e40c38);
    struct shape {
        int n_in, n_out, groups;
    };
    // one row; 20 and 35 rows a work-group, so two and three turns of 16; the last work-group shorter than the others;
    // the hyper-connections' and the recurrent layers' shares of the rows; more rows than a work-group takes
    std::vector<shape> shapes = {{1024, 1, 10}, {1024, 40, 2}, {2048, 35, 1}, {2048, 23, 10},
                                 {4096, 64, 10}, {8192, 52, 2}, {1024, 300, 1}};
    if (sanitized()) {
        shapes = {{1024, 18, 1}, {4096, 5, 2}};
    }
    const q4t::dev_buf<float> gates(std::vector<float>{0.5f, -1.25f, 0.0f, 3.0f, 0.1f, 1.0f, -0.0f, 7.0f});
    size_t                    lead = 8;
    for (const shape & s : shapes) {
        const int ldx = s.n_in + 4, ldy = s.n_out + 3;
        for (const bool odd : {false, true}) {
            if (!odd && sanitized()) {
                continue;
            }
            lead ^= 8;  // the rows need an 8-byte boundary, not a 16-byte one
            buffers d{q4t::dev_buf<uint8_t>(q8_bytes(r, s.n_in, s.n_out, lead, odd)),
                      q4t::dev_buf<float>(inputs(r, s.n_in, ldx)), q4t::dev_buf<float>((size_t) (8 * ldy)),
                      q4t::dev_buf<float>((size_t) (8 * ldy))};
            const q4a_mm a = product(d, s.n_in, s.n_out, lead, ldx, ldy);
            auto both = [&](const std::string & what, const q4a_mm & m) {
                const std::string name = "q8_0 wide " + std::to_string(s.n_in) + " x " + std::to_string(s.n_out) +
                                         (odd ? ", odd factors, " : ", ") + what;
                Q4T_CHECK(q4d_wide_takes(m), "%s: not taken", name.c_str());
                const auto want = run(d, [&] { q4g_dec_mm((q4g_stream_t) 0, m); });
                q4t::check_bits(name, run(d, [&] { q4g_dec_mm((q4g_stream_t) 0, m, 0, s.groups); }), want);
            };
            q4a_mm m = a;
            for (int T : {1, 3, 8}) {
                m.T = T;
                if (T != 3 || !sanitized()) {
                    both("T " + std::to_string(T), m);
                }
            }
            m       = a;
            m.T     = 2;
            m.epi   = q4_epi_scale;
            m.alpha = 0.3f;
            both("scaled", m);
            m           = a;
            m.T         = 7;
            m.epi       = q4_epi_col;
            m.col_scale = gates.p;
            both("a scale a column", m);
            m       = a;
            m.T     = 4;
            m.epi   = q4_epi_scale_silu_lo;
            m.alpha = 0.25f;
            m.n_lo  = s.n_out - s.n_out / 5;
            m.y2    = d.y2.p;
            m.ldy2  = ldy;
            both("silu, the last rows apart", m);  // the hyper-connections' down and inject
        }
    }
}

Q4T_CASE(launcher) {
    q4t::rng r(0x3b1f77d2);
    // whether the launch ran the kernel with 8-byte loads (known in the emulation only: elsewhere what is expected)
    auto wide = [&](const std::function<void()> & launch, int n_in, bool expected) {
#if defined(Q4_GPU_EMU)
        void (*k)(const q4a_mm, int) = n_in == 1024   ? &q4k_dec_q8_0_wide_entry<q4d_wide_nt, 1>
                                       : n_in == 2048 ? &q4k_dec_q8_0_wide_entry<q4d_wide_nt, 2>
                                       : n_in == 4096 ? &q4k_dec_q8_0_wide_entry<q4d_wide_nt, 4>
                                                      : &q4k_dec_q8_0_wide_entry<q4d_wide_nt, 8>;
        bool seen = false, other = false;
        q4emu::launch_listener() = [&](const void * e) {
            (e == reinterpret_cast<const void *>(k) ? seen : other) = true;
        };
        launch();
        q4emu::launch_listener() = nullptr;
        Q4T_CHECK(seen != other, "one launch is one kernel");
        (void) expected;
        return seen;
#else
        (void) n_in;
        launch();
        return expected;
#endif
    };
    struct launch_case {
        const char * what;
        int          n_in, n_out, at, x_at, odd_ldx, groups;
        bool         takes;
    };
    const launch_case cases[] = {{"no work-groups given", 1024, 8, 0, 0, 0, 0, true},
                                 {"rows of 1024 values", 1024, 8, 0, 0, 0, 4, true},
                                 {"rows of 2048 values", 2048, 8, 0, 0, 0, 4, true},
                                 {"rows of 4096 values", 4096, 8, 8, 0, 0, 4, true},
                                 {"rows of 8192 values", 8192, 8, 0, 0, 0, 4, true},
                                 {"rows of 1536 values", 1536, 8, 0, 0, 0, 4, false},
                                 {"rows of 3072 values", 3072, 8, 0, 0, 0, 4, false},
                                 {"rows of 9216 values", 9216, 8, 0, 0, 0, 4, false},
                                 {"a weight at a 4-byte boundary", 1024, 8, 4, 0, 0, 4, false},
                                 {"inputs at a 4-byte boundary", 1024, 8, 0, 1, 0, 4, false},
                                 {"columns of an odd stride", 1024, 8, 0, 0, 1, 4, false}};
    for (const launch_case & c : cases) {
        if (sanitized() && c.n_in > 4096) {
            continue;
        }
        const int ldx = c.n_in + 4 + c.odd_ldx;
        buffers   d{q4t::dev_buf<uint8_t>(q8_bytes(r, c.n_in, c.n_out, (size_t) c.at, false)),
                  q4t::dev_buf<float>(q4t::normal_vec(r, (size_t) (2 * ldx + 4))),
                  q4t::dev_buf<float>((size_t) (2 * c.n_out)), q4t::dev_buf<float>(1)};
        q4a_mm    a = product(d, c.n_in, c.n_out, (size_t) c.at, ldx, c.n_out);
        a.x += c.x_at;
        a.T = 2;
        Q4T_CHECK(q4d_wide_takes(a) == c.takes, "%s: %s", c.what, c.takes ? "not taken" : "taken");
        const auto want     = run(d, [&] { q4g_dec_mm((q4g_stream_t) 0, a); });
        const bool expected = c.takes && c.groups > 0;
        bool       seen     = false;
        const auto got      = run(d, [&] {
            seen = wide([&] { q4g_dec_mm((q4g_stream_t) 0, a, 0, c.groups); }, c.n_in, expected);
        });
        Q4T_CHECK(seen == expected, "%s: the launcher %s", c.what, seen ? "took it" : "left it alone");
        q4t::check_bits(std::string("q8_0 through the launcher, ") + c.what, got, want);
    }
    q4t::dev_buf<uint8_t> bytes(q8_bytes(r, 1024, 8, 0, false));
    q4t::dev_buf<float>   x(1024), y(8);
    const int32_t         col  = 0;
    const uint8_t * const none = nullptr;
    q4a_mm                a{};
    a.w.type = q4::T_Q8_0, a.w.n_in = 1024, a.w.n_out = 8, a.w.row_bytes = 1088, a.w.data = bytes.p;
    a.x = x.p, a.ldx = 1024, a.y = y.p, a.ldy = 8, a.T = 1;
    q4a_mm gathered = a, table = a, other = a;
    gathered.cols   = &col;
    table.w.experts = &none;
    other.w.type    = q4::T_Q5_K;
    Q4T_CHECK(q4d_wide_takes(a) && !q4d_wide_takes(gathered) && !q4d_wide_takes(table) && !q4d_wide_takes(other),
              "gathered columns, a table of experts or another type: taken");
    q4g_dec_mm_check();
    q4g_dec_q5k_wide_check();
    q4t::record("dec q8_0 wide, context check", "F", 0.0, 0.0, true, "every instance runs its threads");
}

// rows of Q5_K from every code and scale; `odd` as in q8_bytes, for either factor
std::vector<uint8_t> q5_bytes(q4t::rng & r, int n_in, int n_out, bool odd) {
    const size_t         per = (size_t) n_in / 256, blocks = per * (size_t) n_out;
    std::vector<uint8_t> b(blocks * 176);
    for (auto & v : b) {
        v = (uint8_t) r.u32();
    }
    const uint16_t kinds[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00};
    for (size_t k = 0; k < blocks; ++k) {
        uint8_t *    block = b.data() + k * 176;
        const size_t row   = k / per % 8;
        for (int i = 0; i < 2; ++i) {
            uint16_t d = (uint16_t) ((r.u32() & 0x83ffu) | ((uint32_t) r.range(0, 30) << 10));
            if (odd && row < 7 && r.range(0, 3) == 0) {
                d = kinds[row];
            }
            std::memcpy(block + 2 * i, &d, 2);
        }
        if (odd && r.range(0, 3) == 0) {  // the scales, or the codes, all zero or all at their largest
            const bool scales = r.range(0, 1) != 0;
            std::memset(block + (scales ? 4 : 16), r.range(0, 1) != 0 ? 0xff : 0x00, scales ? 12 : 160);
        }
    }
    return b;
}

q4a_mm q5_product(const uint8_t * w, const float * x, float * y, int n_in, int n_out, int ldx, int ldy) {
    q4a_mm a{};
    a.w.type      = q4::T_Q5_K;
    a.w.n_in      = n_in;
    a.w.n_out     = n_out;
    a.w.row_bytes = q4::row_bytes(q4::T_Q5_K, n_in);
    a.w.data      = w;
    a.x           = x;
    a.ldx         = ldx;
    a.y           = y;
    a.ldy         = ldy;
    a.T           = 1;
    return a;
}

// one row; turns that are full, that end within a team of rows, and more rows than a work-group takes
const std::vector<std::pair<int, int>> & q5_shapes() {
    static const std::vector<std::pair<int, int>> all = {{1, 10}, {40, 2}, {23, 10}, {35, 1}, {512, 10}, {300, 1}};
    static const std::vector<std::pair<int, int>> few = {{21, 1}, {5, 2}};
    return sanitized() ? few : all;
}

Q4T_CASE(q5_down) {
    q4t::rng r(0x5d0a11e7);
    for (const auto & s : q5_shapes()) {
        const int n_in = 512, n_out = s.first, ldx = n_in + 4, ldy = n_out + 3;
        for (const bool odd : {false, true}) {
            buffers d{q4t::dev_buf<uint8_t>(q5_bytes(r, n_in, n_out, odd)), q4t::dev_buf<float>(inputs(r, n_in, ldx)),
                      q4t::dev_buf<float>((size_t) (8 * ldy)), q4t::dev_buf<float>((size_t) (8 * ldy))};
            for (int c = 0; c < (sanitized() ? 2 : 8); ++c) {  // every kind of inputs, one column and two
                for (int T = 1; T <= 2 && c + T <= 8; ++T) {
                    q4a_mm a = q5_product(d.w.p, d.x.p + c * ldx, d.y.p, n_in, n_out, ldx, ldy);
                    a.T      = T;
                    a.epi    = c % 2 != 0 ? q4_epi_scale : q4_epi_none;
                    a.alpha  = c % 2 != 0 ? 0.3f : 1.0f;
                    const std::string name = "q5_K wide down, " + std::to_string(n_out) + " rows" +
                                             (odd ? ", odd factors" : "") + ", column " + std::to_string(c) + ", T " +
                                             std::to_string(T);
                    const auto want = run(d, [&] { q4g_dec_mm((q4g_stream_t) 0, a); });
                    q4t::check_bits(name, run(d, [&] { q4g_dec_mm((q4g_stream_t) 0, a, 0, s.second); }), want);
                }
            }
        }
    }
}

Q4T_CASE(q5_pair) {
    q4t::rng r(0x5d0a11e8);
    for (const auto & s : q5_shapes()) {
        const int n_in = 2048, n_out = s.first, ldx = n_in + 4;
        for (const bool odd : {false, true}) {
            const q4t::dev_buf<uint8_t> up(q5_bytes(r, n_in, n_out, odd));
            buffers d{q4t::dev_buf<uint8_t>(q5_bytes(r, n_in, n_out, odd)), q4t::dev_buf<float>(inputs(r, n_in, ldx)),
                      q4t::dev_buf<float>((size_t) (3 * n_out)), q4t::dev_buf<float>(1)};
            for (int c = 0; c < (sanitized() ? 2 : 8); ++c) {
                for (int T = 1; T <= 2 && c + T <= 8; ++T) {
                    q4a_mm g = q5_product(d.w.p, d.x.p + c * ldx, d.y.p, n_in, n_out, ldx, n_out), u = g;
                    g.T = u.T = T;
                    u.w.data  = up.p;
                    const std::string name = "q5_K wide gate and up, " + std::to_string(n_out) + " rows" +
                                             (odd ? ", odd factors" : "") + ", column " + std::to_string(c) + ", T " +
                                             std::to_string(T);
                    const auto want = run(d, [&] { q4g_shexp_gu_swiglu((q4g_stream_t) 0, g, u, d.y.p); });
                    q4t::check_bits(
                        name, run(d, [&] { q4g_shexp_gu_swiglu((q4g_stream_t) 0, g, u, d.y.p, 0, s.second); }), want);
                }
            }
        }
    }
}

Q4T_CASE(q5_launcher) {
    q4t::rng              r(0x5d0a11e9);
    q4t::dev_buf<uint8_t> w(q5_bytes(r, 2048, 16, false)), w2(q5_bytes(r, 2048, 16, false));
    q4t::dev_buf<float>   x(q4t::normal_vec(r, 3 * 2052)), y(64);
    const int32_t         col  = 0;
    const uint8_t * const none = nullptr;
    const q4a_mm          a = q5_product(w.p, x.p, y.p, 512, 16, 516, 16);
    const q4a_mm          b = q5_product(w.p, x.p, y.p, 2048, 16, 2052, 16);
    Q4T_CHECK(q4d_q5w_takes(a, 2, false) && q4d_q5w_takes(b, 4, true), "the shared expert's shapes: not taken");
    Q4T_CHECK(!q4d_q5w_takes(a, 1, false) && !q4d_q5w_takes(b, 2, true), "rows in other groups: taken");
    const std::pair<const char *, std::function<void(q4a_mm &)>> others[] = {
        {"another type", [](q4a_mm & e) { e.w.type = q4::T_Q4_K; }},
        {"longer rows", [](q4a_mm & e) { e.w.n_in *= 2; }},
        {"padded rows", [](q4a_mm & e) { e.w.row_bytes += 16; }},
        {"three columns", [](q4a_mm & e) { e.T = 3; }},
        {"a table of experts", [&](q4a_mm & e) { e.w.experts = &none; }},
        {"a weight at an 8-byte boundary", [](q4a_mm & e) { e.w.data += 8; }},
        {"gathered columns", [&](q4a_mm & e) { e.cols = &col; }},
        {"inputs at a 4-byte boundary", [](q4a_mm & e) { e.x += 1; }},
        {"columns of an odd stride", [](q4a_mm & e) { e.ldx += 1; }},
    };
    for (const auto & o : others) {
        q4a_mm e = a, f = b;
        o.second(e);
        o.second(f);
        Q4T_CHECK(!q4d_q5w_takes(e, 2, false) && !q4d_q5w_takes(f, 4, true), "%s: taken", o.first);
    }
#if defined(Q4_GPU_EMU)
    q4a_mm u = b;
    u.w.data = w2.p;
    for (const int groups : {0, 10}) {
        for (int T = 1; T <= 2; ++T) {
            int  wide = 0, launches = 0;
            auto is   = [](const void * e, auto k) { return e == reinterpret_cast<const void *>(k); };
            q4emu::launch_listener() = [&](const void * e) {
                ++launches;
                wide += T == 1 ? is(e, &q4k_dec_q5k_wide_entry<2, 1, 1, false>) ||
                                     is(e, &q4k_dec_q5k_wide_entry<4, 2, 1, true>)
                               : is(e, &q4k_dec_q5k_wide_entry<2, 1, 2, false>) ||
                                     is(e, &q4k_dec_q5k_wide_entry<4, 2, 2, true>);
            };
            q4a_mm e = a, g = b, v = u;
            e.T = g.T = v.T = T;
            q4g_dec_mm((q4g_stream_t) 0, e, 0, groups);
            q4g_shexp_gu_swiglu((q4g_stream_t) 0, g, v, y.p, 0, groups);
            sync_dev();
            q4emu::launch_listener() = nullptr;
            Q4T_CHECK(launches == 2 && wide == (groups > 0 ? 2 : 0), "%d work-groups, T %d: %d of %d launches wide",
                      groups, T, wide, launches);
        }
    }
#endif
}

Q4T_CASE(f32_order) {
    q4t::rng            r(0x5d0a11ea);
    const int           n_in = 2048, rows = 257;  // the router's rows, then the shared gate's one
    std::vector<float>  wide((size_t) (n_in * rows));
    std::vector<uint8_t> half(wide.size() * 2);
    for (size_t i = 0; i < wide.size(); ++i) {  // any finite 16-bit value, zeros and subnormal ones too
        uint32_t u = (r.u32() & 0x807f0000u) | ((uint32_t) (r.range(0, 15) == 0 ? 0 : r.range(100, 130)) << 23);
        std::memcpy(&wide[i], &u, 4);
        u >>= 16;
        std::memcpy(&half[2 * i], &u, 2);
    }
    const q4t::dev_buf<float>   w32(wide), x(inputs(r, n_in, n_in + 4));
    const q4t::dev_buf<uint8_t> w16(half);
    q4t::dev_buf<float>         y((size_t) (8 * 260));
    auto product = [&](bool is16, int first, int n_out, int T, int col) {
        q4a_mm a{};
        a.w.type      = is16 ? q4::T_BF16 : q4::T_F32;
        a.w.n_in      = n_in;
        a.w.n_out     = n_out;
        a.w.row_bytes = q4::row_bytes(a.w.type, n_in);
        a.w.f32_order = is16 ? 1 : 0;
        a.w.data      = (is16 ? w16.p : reinterpret_cast<const uint8_t *>(w32.p)) + (uint64_t) first * a.w.row_bytes;
        a.x           = x.p + col * (n_in + 4);
        a.ldx         = n_in + 4;
        a.y           = y.p + first;
        a.ldy         = 260;
        a.T           = T;
        return a;
    };
    for (const int T : {1, 2, 3, 4, 8}) {
        for (int col = 0; col + T <= 8; col += T) {
            for (const bool alone : {false, true}) {
                if (sanitized() && (T != 2 || col > 0 || alone)) {
                    continue;
                }
                std::vector<float> got[2];
                for (const bool is16 : {false, true}) {
                    y.fill_bytes(0x5a);
                    const q4a_mm a[2] = {product(is16, 0, 256, T, col), product(is16, 256, 1, T, col)};
                    Q4T_CHECK(q4g_dec_mm_multi_supported(a, 2) && !q4g_dec_bf16_v2_multi_supported(a, 2),
                              "the router's launch, 16 bits %d: not the one with F32's order", (int) is16);
                    if (alone) {
                        q4g_dec_mm((q4g_stream_t) 0, a[0]);
                        q4g_dec_mm((q4g_stream_t) 0, a[1]);
                    } else {
                        q4g_dec_mm_multi((q4g_stream_t) 0, a, 2);
                    }
                    sync_dev();
                    got[is16 ? 1 : 0] = y.download();
                }
                q4t::check_bits("router in 16 bits, T " + std::to_string(T) + ", column " + std::to_string(col) +
                                    (alone ? ", alone" : ""),
                                got[1], got[0]);
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_dec_q8_wide");
}
