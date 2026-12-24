// Project Maya - qwen4moe
//
// test_dec_q8_wide.cpp - the decode GEMV of a Q8_0 weight with 8-byte loads (gpu/q4k_dec_q8_wide.h):
//   codes       its two ways to read an int8 out of a word, for every 16 bits and with others above them
//   same_bits   against q4k_dec_q8_0 (gpu/q4k_dec_mm.h), bit for bit: rows of 1024 to 8192 values, fewer rows than
//               work-groups up to more than they take at a time, 1 to 8 columns, every code, block factors and inputs
//               that are zero, subnormal or not finite, every epilogue; nothing else is written
//   launcher    q4g_dec_mm runs this kernel only when it is given work-groups to share the rows among, and only for a
//               launch the kernel can take; the bits are q4k_dec_q8_0's either way; the context check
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
    q4t::record("dec q8_0 wide, context check", "F", 0.0, 0.0, true, "every instance runs its threads");
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_dec_q8_wide");
}
