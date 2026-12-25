// Project Maya - qwen4moe
//
// test_lane_fast.cpp - GGUF routed experts on the host in the card's fast arithmetic (q4_dev_lane_fast.h), bit for bit
// against the card's own passes (gpu/q4k_gemvf.h: q4k_quantf, q4k_moevf_rows, q4k_moevf_down; gpu/q4k_moefast.h for
// rows too long for them):
//   silu        silu(g) u for a sample of all floats, against q4x_silu
//   formats     every format the lane takes, as gate and up and as down, at both precisions and at the widths of the
//               real files; 1 to 8 inputs, 1 to 8 slots, experts asked for twice
//   largest     every format's largest weights times inputs of the same signs: the largest sums there are
//   inputs      blocks of the input that are zero, of one size, infinite or not a number, and gates beyond +-80; on a
//               card also blocks so small that their scale overflows, which only its conversions decide
//   threads     pools of 1 to 20 threads and none; rows further apart than they are wide: nothing else is written
//   refuse      the formats, widths and tables q4_lane_fast_check refuses; an expert id out of range; too large a step
//
// One source for every backend (tests/qwen4moe/gpu/q4_test_util.h): the emulation at widths 16, 32 and 64, or a card
// (gpu_real/q4_real_lane_fast.cu), whose passes then give the bits to compare with.

#include "gpu/q4k_moefast.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if !defined(Q4T_LINKED_LAUNCHERS)
#    include "../../../src/qwen4moe/gpu/q4g_elem.cu"
#    include "../../../src/qwen4moe/gpu/q4g_gemvf.cu"
#    include "../../../src/qwen4moe/gpu/q4g_moefast.cu"
#else
#    include "gpu/q4k_elem.h"
#endif

#include "q4_dev_lane_fast.h"
#include "q4_dev_lane_fitq.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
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

struct format {
    uint32_t     type;
    const char * name;
    bool         offset;  // a minimum beside the scale
};
const format formats[] = {{q4::T_IQ2_XS, "IQ2_XS", false}, {q4::T_IQ2_S, "IQ2_S", false},
                          {q4::T_IQ3_XXS, "IQ3_XXS", false}, {q4::T_IQ3_S, "IQ3_S", false},
                          {q4::T_IQ4_XS, "IQ4_XS", false}, {q4::T_Q4_K, "Q4_K", true}};

// Matrices of n_expert experts, any bytes but for the block factors, which are finite, of every size and either sign.
struct matrices {
    uint32_t                     type = 0;
    int32_t                      n_in = 0, n_out = 0;
    uint64_t                     rb = 0;
    std::vector<uint8_t>         host;
    std::vector<const uint8_t *> at;  // host: per expert its first row
    std::unique_ptr<q4t::dev_buf<uint8_t>> dev;

    matrices(q4t::rng & r, const format & f, int32_t nin, int32_t nout, int32_t n_expert) :
        type(f.type), n_in(nin), n_out(nout), rb(q4::row_bytes(f.type, nin)) {
        const uint64_t each = rb * (uint64_t) nout, block = q4::row_bytes(f.type, 256);
        host.resize((size_t) (each * (uint64_t) n_expert));
        for (auto & v : host) {
            v = (uint8_t) r.u32();
        }
        for (uint64_t b = 0; b < host.size(); b += block) {
            for (int k = 0; k < (f.offset ? 2 : 1); ++k) {
                const uint16_t h = (uint16_t) ((r.u32() & 0x83ffu) | ((uint32_t) r.range(0, 30) << 10));
                std::memcpy(&host[(size_t) b + 2 * (size_t) k], &h, 2);
            }
        }
        for (int32_t e = 0; e < n_expert; ++e) {
            at.push_back(host.data() + (uint64_t) e * each);
        }
        dev.reset(new q4t::dev_buf<uint8_t>(host));
    }
    q4_wdesc desc() const {
        q4_wdesc w;
        w.data          = dev->p;
        w.type          = type;
        w.n_in          = n_in;
        w.n_out         = n_out;
        w.row_bytes     = rb;
        w.expert_stride = rb * (uint64_t) n_out;
        return w;
    }
};

struct layer {
    int32_t  n_expert;
    matrices gate, up, down;
    layer(q4t::rng & r, const format & gu, const format & dn, int32_t n_embd, int32_t n_ff, int32_t ne) :
        n_expert(ne), gate(r, gu, n_embd, n_ff, ne), up(r, gu, n_embd, n_ff, ne), down(r, dn, n_ff, n_embd, ne) {}
    q4_lane_fast_layer host() const {
        q4_lane_fast_layer l;
        l.gu_type   = gate.type;
        l.down_type = down.type;
        l.n_embd    = gate.n_in;
        l.n_ff      = gate.n_out;
        l.n_expert  = n_expert;
        l.gate      = gate.at.data();
        l.up        = up.at.data();
        l.down      = down.at.data();
        return l;
    }
};

struct step {
    int32_t              T, k, ls, xs, ys;  // tokens, slots of each, and how far apart their rows are
    std::vector<float>   x, wts;
    std::vector<int32_t> sel;

    step(q4t::rng & r, const layer & l, int32_t tokens, int32_t slots, float scale = 1.0f) :
        T(tokens), k(slots), ls(slots + 1), xs(l.gate.n_in + 32), ys(l.gate.n_in + 5) {
        x.assign((size_t) (T * xs), 777.0f);
        wts.resize((size_t) (T * ls));
        sel.assign((size_t) (T * ls), -1);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t i = 0; i < l.gate.n_in; ++i) {
                x[(size_t) (t * xs + i)] = r.normal() * scale;
            }
            for (int32_t j = 0; j < ls; ++j) {
                wts[(size_t) (t * ls + j)] = 0.01f + (float) r.range(0, 1000) / 3000.0f;
                if (j < k) {
                    sel[(size_t) (t * ls + j)] = r.range(0, l.n_expert - 1);
                }
            }
        }
    }
};

// the card's passes: the inputs as codes, gate and up, silu(gate) up, that as codes, the down rows summed in slot order
std::vector<float> card(const layer & l, const step & s, int prec) {
    const int32_t         E = l.gate.n_in, ff = l.gate.n_out, slots = s.T * s.ls;
    const int32_t         lx = (int32_t) q4_xq_row_floats(E, prec), la = (int32_t) q4_xq_row_floats(ff, prec);
    q4t::dev_buf<float>   x(s.x), w(s.wts), xq((size_t) (s.T * lx)), act((size_t) (slots * 2 * ff));
    q4t::dev_buf<float>   aq((size_t) (slots * la)), out((size_t) (s.T * s.ys));
    q4t::dev_buf<int32_t> sel(s.sel);
    act.fill_bytes(0);
    out.fill_bytes(0x5a);
    q4a_mm q{};
    q.w   = l.gate.desc();
    q.x   = x.p;
    q.ldx = s.xs;
    q.y   = xq.p;
    q.ldy = lx;
    q.T   = s.T;
    q4g_quant_fast((q4g_stream_t) 0, q, prec);
    q4a_moevf g{};
    g.mm.w = l.gate.desc();
    g.mm.T = s.T;
    g.x    = xq.p;
    g.ldx  = lx;
    g.sel  = sel.p;
    g.lsel = s.ls;
    g.k0   = s.ls;
    g.k_il = s.k;
    g.y    = act.p;
    g.ldy  = 2 * ff;
    if (q4g_moevf_supported(l.gate.type, l.gate.rb)) {
        q4g_moevf_rows((q4g_stream_t) 0, g, prec);
        g.mm.w = l.up.desc();
        g.y    = act.p + ff;
        q4g_moevf_rows((q4g_stream_t) 0, g, prec);
        q4a_elem e{};
        e.op   = q4_elem_swiglu;
        e.a    = act.p;
        e.lda  = 2 * ff;
        e.b    = act.p + ff;
        e.ldb  = 2 * ff;
        e.y    = act.p;
        e.ldy  = 2 * ff;
        e.rows = slots;
        e.n    = ff;
        q4g_elem((q4g_stream_t) 0, e);
    } else {
        q4g_moef_gu_swiglu((q4g_stream_t) 0, g, l.up.desc(), prec, true);
    }
    q.w   = l.down.desc();
    q.x   = act.p;
    q.ldx = 2 * ff;
    q.y   = aq.p;
    q.ldy = la;
    q.T   = slots;
    q4g_quant_fast((q4g_stream_t) 0, q, prec);
    g.mm.w = l.down.desc();
    g.src  = aq.p;
    g.ldq  = la;
    g.wts  = w.p;
    g.lwt  = s.ls;
    g.y    = out.p;
    g.ldy  = s.ys;
    q4g_moevf_down((q4g_stream_t) 0, g, prec);
    sync_dev();
    return out.download();
}

std::vector<float> lane(const layer & l, const step & s, int prec, q4_lane_pool * pool = nullptr) {
    const q4_lane_fast_layer h   = l.host();
    const std::string        why = q4_lane_fast_check(h, prec);
    Q4T_CHECK(why.empty(), "refused: %s", why.c_str());
    std::vector<float> y((size_t) (s.T * s.ys));
    std::memset(y.data(), 0x5a, y.size() * sizeof(float));
    q4_lane_fast      f(h.n_embd, h.n_ff, s.T * s.k);
    q4_lane_fast_step st;
    st.T   = s.T;
    st.k   = s.k;
    st.x   = s.x.data();
    st.xs  = s.xs;
    st.sel = s.sel.data();
    st.ls  = s.ls;
    st.wts = s.wts.data();
    st.lw  = s.ls;
    st.y   = y.data();
    st.ys  = s.ys;
    f.run(h, prec, st, pool);
    return y;
}

bool have_lane() {
    static const uint8_t         row[256] = {};
    static const uint8_t * const one[1]   = {row};
    q4_lane_fast_layer           l;
    l.gu_type = l.down_type = q4::T_IQ2_XS;
    l.n_embd = l.n_ff = 256;
    l.n_expert        = 1;
    l.gate = l.up = l.down = one;
    const std::string why  = q4_lane_fast_check(l, 1);
    if (!why.empty()) {
        std::printf("  not run: %s\n", why.c_str());
    }
    return why.empty();
}

Q4T_CASE(silu) {
    if (!have_lane()) {
        return;
    }
    std::vector<float> g, u, got, want;
    auto every = [&](uint64_t from, uint64_t to, uint64_t by) {  // the floats of these bits
        for (uint64_t i = from; i < to; i += by) {
            const uint32_t b = (uint32_t) i;
            float          v;
            std::memcpy(&v, &b, 4);
            g.push_back(v);
            u.push_back((i & 1) != 0 ? 1.0f : -0.37f);
        }
    };
    every(0, 0x100000000ull, 10007);
    every(0x39800000u, 0x42a00000u, 97);  // 2^-12 to 80, where the exponential's last bits decide, and -2^-12 to -80
    every(0xb9800000u, 0xc2a00000u, 97);
    for (int k = -2000; k <= 2000; ++k) {  // eight at a time from both sides of the limits
        g.push_back((float) k * 0.05f);
        u.push_back(3.0f);
    }
    got.resize(g.size());
    want.resize(g.size());
    q4_lane_fast_swiglu(g.data(), u.data(), (int) g.size(), got.data());
    for (size_t i = 0; i < g.size(); ++i) {
        want[i] = q4x_silu(g[i]) * u[i];
    }
    q4t::check_bits("silu(g) u", got, want);
}

Q4T_CASE(formats) {
    if (!have_lane()) {
        return;
    }
    q4t::rng r(0x5ad31e07);
    for (const format & gu : formats) {
        for (const format & dn : formats) {
            const bool same = gu.type == dn.type;
            const layer l(r, gu, dn, same ? 1024 : 512, same ? 512 : 256, 5);
            for (int prec : {1, 2}) {
                const step s(r, l, same ? 3 : 1, same ? 8 : 2);
                q4t::check_bits(std::string(gu.name) + " with " + dn.name + ", precision " + std::to_string(prec),
                                lane(l, s, prec), card(l, s, prec));
            }
        }
    }
    // the widths of the real files, and the numbers of inputs and slots
    const format & xs = formats[0], & su = formats[1], & xxs = formats[2], & s3 = formats[3], & i4 = formats[4],
                 & k4 = formats[5];
    const std::pair<const format *, const format *> files[] = {{&xs, &su}, {&su, &xxs}, {&xxs, &s3},
                                                               {&xxs, &i4}, {&s3, &k4}, {&i4, &k4}, {&k4, &k4}};
    for (const auto & f : files) {
        const layer l(r, *f.first, *f.second, 2048, 512, 2);
        const step  s(r, l, 1, 2);
        q4t::check_bits(std::string(f.first->name) + " with " + f.second->name + ", 2048 by 512", lane(l, s, 1),
                        card(l, s, 1));
    }
    const layer l(r, xs, su, 256, 256, 4);  // (one block a row: the odd lanes stay empty)
    for (int T : {1, 2, 5, 8}) {
        for (int k : {1, 3, 7, 8}) {
            const step s(r, l, T, k);
            q4t::check_bits(std::to_string(T) + " inputs, " + std::to_string(k) + " slots", lane(l, s, 1),
                            card(l, s, 1));
        }
    }
}

Q4T_CASE(largest) {
    if (!have_lane()) {
        return;
    }
    q4t::rng      r(0x3a11);
    const int32_t E = 512, ff = 256;
    for (const format & f : formats) {
        // row o: every byte is o, so that each codebook entry and each sign pattern fills a row
        layer                              l(r, f, f, E, ff, 1);
        std::vector<std::pair<float, int>> size;
        std::vector<float>                 w((size_t) E);
        const uint64_t                     block = q4::row_bytes(f.type, 256);
        for (matrices * m : {&l.gate, &l.up}) {
            for (size_t i = 0; i < m->host.size(); ++i) {
                const size_t at     = i % (size_t) block;
                const bool   factor = at < (f.offset ? 4u : 2u);  // 2^-10
                m->host[i]          = (uint8_t) (!factor ? i / m->rb : at % 2 != 0 ? 0x14 : 0);
            }
            m->dev.reset(new q4t::dev_buf<uint8_t>(m->host));
        }
        for (int o = 0; o < ff; ++o) {
            float sum = 0.0f;
            q4::dequantize_row(f.type, l.gate.at[0] + (uint64_t) o * l.gate.rb, w.data(), E);
            for (float v : w) {
                sum += std::fabs(v);
            }
            size.push_back({sum, o});
        }
        std::sort(size.rbegin(), size.rend());
        step s(r, l, 8, 1);  // the four largest rows, and the same with the other sign: codes of +-127
        for (int t = 0; t < 8; ++t) {
            const int o = size[(size_t) (t / 2)].second;
            q4::dequantize_row(f.type, l.gate.at[0] + (uint64_t) o * l.gate.rb, w.data(), E);
            for (int i = 0; i < E; ++i) {
                s.x[(size_t) (t * s.xs + i)] = (w[(size_t) i] < 0.0f) == (t % 2 == 0) ? -0.01f : 0.01f;
            }
        }
        for (int prec : {1, 2}) {
            q4t::check_bits(std::string(f.name) + ", the largest sums, precision " + std::to_string(prec),
                            lane(l, s, prec), card(l, s, prec));
        }
    }
}

Q4T_CASE(inputs) {
    if (!have_lane()) {
        return;
    }
    q4t::rng r(0x11c7a9b3);
    for (const format & f : formats) {
        const layer l(r, f, f, 512, 256, 3);
        for (int prec : {1, 2}) {
            step s(r, l, 5, 3);
            for (int i = 0; i < 512; ++i) {
                float * const x = s.x.data() + i;
                const int     u = i / 32;
                x[0]            = u % 3 == 0 ? (i % 2 != 0 ? 0.0f : -0.0f) : x[0];    // some units of zeros
                x[s.xs]         = 0.0f;                                               // nothing at all
                x[2 * s.xs]     = i % 2 != 0 ? 1.5f : -1.5f;                          // codes of +-127 only
                x[3 * s.xs] *= 400.0f;                                                // gates far beyond +-80
                x[4 * s.xs] *= u == 5 ? 1e-30f : u == 6 ? 1e30f : 1.0f;               // units of very different size
            }
            q4t::check_bits(std::string(f.name) + ", odd inputs, precision " + std::to_string(prec), lane(l, s, prec),
                            card(l, s, prec));
            if (!f.offset) {  // (the sum of a unit's codes, which only an offset reads, means nothing then)
                step n(r, l, 3, 3);
                n.x[(size_t) 70]            = NAN;
                n.x[(size_t) (n.xs + 300)]  = INFINITY;
                n.x[(size_t) (n.xs + 301)]  = -INFINITY;
                for (int i = 0; i < 32; ++i) {
                    n.x[(size_t) (2 * n.xs + 64 + i)] = NAN;
                }
                q4t::check_bits(std::string(f.name) + ", not finite, precision " + std::to_string(prec),
                                lane(l, n, prec), card(l, n, prec));
            }
#if !defined(Q4_GPU_EMU)
            step t(r, l, 3, 3);
            for (int i = 0; i < 512; ++i) {
                t.x[(size_t) i] *= i / 32 % 2 != 0 ? 1e-38f : 1.0f;
                t.x[(size_t) (t.xs + i)] *= 1e-41f;
                t.x[(size_t) (2 * t.xs + i)] = i % 32 == 7 ? 1e-44f : 0.0f;
            }
            q4t::check_bits(std::string(f.name) + ", very small, precision " + std::to_string(prec), lane(l, t, prec),
                            card(l, t, prec));
#endif
        }
    }
}

Q4T_CASE(threads) {
    if (!have_lane()) {
        return;
    }
    q4t::rng                 r(0x7f4a7c15);
    const layer              l(r, formats[1], formats[2], 512, 512, 6);
    for (int32_t T : {2, 8}) {  // (more than two inputs are rounded by the pool as well)
        const step               s(r, l, T, 7);
        const std::vector<float> want = card(l, s, 1);
        const std::string        what = std::to_string(T) + " inputs, ";
        q4t::check_bits(what + "no pool", lane(l, s, 1), want);
        for (int n : {1, 2, 3, 10, 20}) {
            q4_lane_pool pool(n);
            for (int again = 0; again < 20; ++again) {
                const std::vector<float> got = lane(l, s, 1, &pool);
                if (again == 0 || std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                    q4t::check_bits(what + std::to_string(pool.max_size()) + " threads", got, want);
                }
            }
        }
    }
}

Q4T_CASE(refuse) {
    if (!have_lane()) {
        return;
    }
    q4t::rng                 r(3);
    const layer              l(r, formats[0], formats[1], 256, 256, 3);
    const q4_lane_fast_layer good = l.host();
    auto refused = [&](const char * what, const q4_lane_fast_layer & h, int prec = 1) {
        Q4T_CHECK(!q4_lane_fast_check(h, prec).empty(), "%s: accepted", what);
    };
    Q4T_CHECK(q4_lane_fast_check(good, 1).empty() && q4_lane_fast_check(good, 2).empty(), "a good layer: refused");
    refused("precision 0", good, 0);
    refused("precision 3", good, 3);
    q4_lane_fast_layer h = good;
    h.gu_type = q4::T_F32, refused("F32 gate and up", h), h = good;
    h.down_type = q4::T_Q6_K, refused("Q6_K down", h), h = good;
    h.n_embd = 128, refused("rows of half a block", h), h = good;
    h.n_ff = 384, refused("rows of one block and a half", h), h = good;
    h.n_expert = 0, refused("no experts", h), h = good;
    h.up = nullptr, refused("no up rows", h), h = good;
    std::vector<const uint8_t *> hole = l.down.at;
    hole[1]                           = nullptr;
    h.down                            = hole.data();
    refused("an expert that is elsewhere", h);

    auto throws = [&](const char * what, step & s, int32_t room) {
        q4_lane_fast       f(256, 256, room);
        std::vector<float> y((size_t) (s.T * s.ys));
        q4_lane_fast_step  st;
        st.T = s.T, st.k = s.k, st.x = s.x.data(), st.xs = s.xs, st.sel = s.sel.data(), st.ls = s.ls;
        st.wts = s.wts.data(), st.lw = s.ls, st.y = y.data(), st.ys = s.ys;
        bool threw = false;
        try {
            f.run(good, 1, st, nullptr);
        } catch (const q4::error &) {
            threw = true;
        }
        Q4T_CHECK(threw, "%s: no error", what);
    };
    step s(r, l, 2, 2);
    throws("a step of 4 slots with room for 3", s, 3);
    s.sel[(size_t) (s.ls + 1)] = 3;
    throws("expert 3 of 3", s, 4);
    s.sel[(size_t) (s.ls + 1)] = -1;
    throws("expert -1", s, 4);
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_lane_fast");
}
