// Project Maya - qwen4moe
//
// A layer's routed experts computed by the host and the card together (q4_dev_moe_share.h), on the card, at the sizes
// of the real files: whatever part the host takes, the bits are those of the card alone; and the time of a layer for
// every part, which is what a start on a small card measures. The experts are random and lie in pinned memory, more of
// them than the CPU's caches hold. Two steps at once, where the card is in the next layer of one before it waits for
// the other's. And a step that is given up while the card waits for the host: the emulation has no queue that
// would show either.
#include "q4_gpu.h"
#include "q4a_moe.h"

#include "q4_dev_forward.h"
#include "q4_dev_lane_fitq.h"
#include "q4_dev_moe_share.h"
#include "q4_gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int E = 2048, ff = 512, ne = 64, k = 8, n_layer = 4;

uint32_t rnd() {
    static uint64_t s = 88172645463325252ull;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (uint32_t) (s >> 32);
}

struct layer {
    uint32_t                  gu = 0, down = 0;
    uint8_t *                 host = nullptr;
    const uint8_t **          table = nullptr;  // on the card: [3][ne]
    q4_moe_share::layer       at;
};

struct card {
    std::unique_ptr<q4_dev_ops> ops;
    q4_dev_moe_share_ops *      share = nullptr;
    q4_dev_fb *                 fb    = nullptr;
    q4_launch                   L{0, q4_queue_compute};
    std::vector<layer>          y;
    struct {  // of a step, or of two at once
        float *   cur = nullptr, * wts = nullptr, * act = nullptr, * rows = nullptr, * sh = nullptr, * out = nullptr;
        int32_t * sel = nullptr;
    } of[2];

    template <class T> T * room(size_t n) { return static_cast<T *>(ops->alloc(0, n * sizeof(T), q4_mem::device)); }

    explicit card(const std::vector<std::pair<uint32_t, uint32_t>> & types) {
        q4::gpu_backend_options o;
        ops   = q4::make_gpu_dev_ops(o);
        share = dynamic_cast<q4_dev_moe_share_ops *>(ops.get());
        fb    = dynamic_cast<q4_dev_fb *>(ops.get());
        fb->reserve_fast(0, 1u << 15);  // (codes of 64 slots' rows of 512 values at precision 2, and more)
        for (int i = 0; i < n_layer; ++i) {
            layer v;
            v.gu                 = types[(size_t) i % types.size()].first;
            v.down               = types[(size_t) i % types.size()].second;
            const uint64_t grb = q4::row_bytes(v.gu, E), drb = q4::row_bytes(v.down, ff);
            const uint64_t each = 2 * ff * grb + E * drb;
            v.host              = static_cast<uint8_t *>(ops->alloc(0, (size_t) (ne * each), q4_mem::host_mapped));
            for (uint64_t b = 0; b + 4 <= ne * each; b += 4) {
                const uint32_t u = rnd();
                std::memcpy(v.host + b, &u, 4);
            }
            std::vector<const uint8_t *> t;
            v.at.il = i, v.at.gu_type = v.gu, v.at.down_type = v.down;
            for (int e = 0; e < ne; ++e) {
                uint8_t * const g = v.host + (uint64_t) e * each;
                v.at.gate.push_back(g);
                v.at.up.push_back(g + ff * grb);
                v.at.down.push_back(g + 2 * ff * grb);
                auto factors = [&](uint8_t * p, uint64_t bytes, uint32_t type) {  // small finite block factors
                    const uint64_t block = q4::row_bytes(type, 256);
                    for (uint64_t b = 0; b < bytes; b += block) {
                        for (int j = 0; j < (type == q4::T_Q4_K ? 2 : 1); ++j) {
                            const uint16_t h = (uint16_t) (0x1400 + (rnd() & 0x83ff));
                            std::memcpy(p + b + 2 * j, &h, 2);
                        }
                    }
                };
                factors(g, 2 * ff * grb, v.gu);
                factors(g + 2 * ff * grb, E * drb, v.down);
            }
            for (const auto * at : {&v.at.gate, &v.at.up, &v.at.down}) {
                t.insert(t.end(), at->begin(), at->end());
            }
            v.table = room<const uint8_t *>(t.size());
            ops->copy(L, v.table, t.data(), t.size() * sizeof(t[0]));
            y.push_back(std::move(v));
        }
        for (auto & b : of) {
            b.cur = room<float>(8 * E), b.wts = room<float>(8 * k), b.act = room<float>(8 * k * 2 * ff);
            b.rows = room<float>(8 * k * E), b.sh = room<float>(8 * E), b.out = room<float>(8 * E);
            b.sel = room<int32_t>(8 * k);
        }
    }

    void inputs(int T, int which = 0) {
        std::vector<float>   x((size_t) (T * E)), w((size_t) (T * k)), s((size_t) (T * E));
        std::vector<int32_t> e((size_t) (T * k));
        for (float & v : x) {
            v = (float) ((int) (rnd() % 2001) - 1000) / 700.0f;
        }
        for (float & v : s) {
            v = (float) ((int) (rnd() % 2001) - 1000) / 500.0f;
        }
        for (float & v : w) {
            v = (float) (rnd() % 1000 + 1) / 4000.0f;
        }
        for (int32_t & v : e) {
            v = (int32_t) (rnd() % ne);
        }
        ops->copy(L, of[which].cur, x.data(), x.size() * 4);
        ops->copy(L, of[which].wts, w.data(), w.size() * 4);
        ops->copy(L, of[which].sh, s.data(), s.size() * 4);
        ops->copy(L, of[which].sel, e.data(), e.size() * 4);
    }

    q4a_moe args(int i, int T, int which = 0) const {
        const auto &  b = of[which];
        const layer & v = y[(size_t) i];
        q4a_moe       a{};
        auto matrix = [&](int which, uint32_t type, int n_in, int n_out) {
            q4_wdesc w;
            w.experts   = v.table + which * ne;
            w.type      = type;
            w.n_in      = n_in;
            w.n_out     = n_out;
            w.row_bytes = q4::row_bytes(type, n_in);
            return w;
        };
        a.gate = matrix(0, v.gu, E, ff), a.up = matrix(1, v.gu, E, ff), a.down = matrix(2, v.down, ff, E);
        a.cur = b.cur, a.ldx = E, a.T = T, a.sel = b.sel, a.lsel = k, a.k0 = k, a.k_il = k, a.wts = b.wts, a.lwt = k;
        a.act = b.act, a.lda = 2 * ff, a.sh = b.sh, a.ldh = E, a.out = b.out, a.ldo = E;
        a.n_ff = ff, a.n_embd = E, a.n_expert = ne;
        return a;
    }

    q4a_moe_share share_args(const q4_moe_share & s, int i, int T, int which) const {
        const auto &  b = of[which];
        q4a_moe_share a{};
        s.memory(i, which, a);
        a.T = T, a.n_embd = E, a.k0 = k, a.k_il = k, a.m = s.slots(i, T, which), a.sel = b.sel, a.wts = b.wts;
        a.cur = b.cur, a.ldx = E, a.rows = b.rows, a.sh = b.sh, a.ldh = E, a.out = b.out, a.ldo = E;
        return a;
    }

    // layer i as the forward queues it (q4_dev_forward.cpp share_begin), up to where the card waits for the host
    void first(const q4_moe_share & s, int i, int T, int which = 0) {
        const q4a_moe e = args(i, T, which);
        const int     m = s.slots(i, T, which), own = k - m;
        fb->set_fast_class(q4fast_experts);
        fb->set_fast(true);
        if (m == 0) {
            ops->moe_up(L, e);
            ops->moe_down(L, e);
            return;
        }
        share->moe_share_send(L, share_args(s, i, T, which));
        if (own > 0) {
            q4a_moe u = e;
            u.sel += m, u.act += m * e.lda, u.k_il = own;
            ops->moe_up(L, u);
            for (int t = 0; t < T; ++t) {
                q4a_moe w = e;
                w.T = own, w.k0 = w.k_il = 1, w.sel = e.sel + t * k + m, w.lsel = 1, w.wts = s.ones(), w.lwt = 1;
                w.act = e.act + (t * k + m) * e.lda, w.sh = nullptr, w.out = of[which].rows + t * own * E, w.ldo = E;
                ops->moe_down(L, w);
            }
        }
    }
    void run(const q4_moe_share & s, int i, int T) {
        first(s, i, T);
        if (s.slots(i, T) > 0) {
            share->moe_share_join(L, share_args(s, i, T, 0));
        }
    }
};

bool check(const char * what, const std::vector<std::pair<uint32_t, uint32_t>> & types) {
    card c(types);
    c.fb->set_fast_class(q4fast_experts);
    c.fb->set_fast(true);
    const int prec = c.share->moe_codes(c.L, c.args(0, 1));
    std::vector<q4_moe_share::layer> layers;
    for (const layer & y : c.y) {
        if (c.share->moe_codes(c.L, c.args((int) (&y - c.y.data()), 1)) != prec) {
            std::fprintf(stderr, "%s: a layer of another precision\n", what);
            return false;
        }
        layers.push_back(y.at);
    }
    q4_moe_share::sizes z;
    z.T_max = 8, z.k0 = z.k_il = k, z.n_embd = E, z.n_ff = ff, z.prec = prec;
    z.threads = std::getenv("THREADS") != nullptr ? std::atoi(std::getenv("THREADS")) : 0;
    q4_moe_share s(*c.ops, c.L, z, std::move(layers));
    for (const int T : {1, 2, 8}) {
        for (int round = 0; round < 3; ++round) {
            c.inputs(T);
            std::vector<uint32_t> want;
            for (int m = 0; m <= k; ++m) {
                s.set_slots(m);
                std::vector<uint32_t> all, one((size_t) (T * E));
                s.begin(T);
                for (int i = 0; i < n_layer; ++i) {
                    c.run(s, i, T);
                    c.ops->copy(c.L, one.data(), c.of[0].out, one.size() * 4);
                    all.insert(all.end(), one.begin(), one.end());
                }
                s.end();
                if (m == 0) {
                    want = all;
                }
                for (size_t j = 0; j < all.size(); ++j) {
                    if (all[j] != want[j]) {
                        std::fprintf(stderr, "%s, T %d, %d of %d slots on the host: value %zu of layer %zu: %08x, the "
                                             "card alone %08x\n",
                                     what, T, m, k, j % one.size(), j / one.size(), all[j], want[j]);
                        return false;
                    }
                }
            }
        }
    }
    // Two steps at once, a layer of one between the two parts of a layer of the other, each against itself alone.
    const int     Tp[2] = {8, 5};
    float * const kept  = c.room<float>((size_t) (2 * n_layer * 8 * E));  // (on the card: a copy to here would wait)
    auto          at    = [&](int which, int i) { return kept + (which * n_layer + i) * 8 * E; };
    for (int round = 0; round < 6; ++round) {
        std::vector<uint32_t> want((size_t) (2 * n_layer * 8 * E)), got(want.size());
        s.set_slots(0);
        c.ops->fill(c.L, kept, 0, want.size() * 4);
        for (int which = 0; which < 2; ++which) {
            c.inputs(Tp[which], which);
            for (int i = 0; i < n_layer; ++i) {
                c.first(s, i, Tp[which], which);
                c.ops->copy(c.L, at(which, i), c.of[which].out, (size_t) (Tp[which] * E) * 4);
            }
        }
        c.ops->copy(c.L, want.data(), kept, want.size() * 4);
        for (const int m : {k, k / 2}) {
            s.set_slots(m);
            c.ops->fill(c.L, kept, 0, want.size() * 4);
            s.begin(Tp[0], Tp[1]);
            for (int i = 0; i <= n_layer; ++i) {
                for (int which = 0; which < 2; ++which) {
                    if (i > 0) {
                        c.share->moe_share_join(c.L, c.share_args(s, i - 1, Tp[which], which));
                        c.ops->copy(c.L, at(which, i - 1), c.of[which].out, (size_t) (Tp[which] * E) * 4);
                    }
                    if (i < n_layer) {
                        c.first(s, i, Tp[which], which);
                    }
                }
            }
            s.end();
            c.ops->copy(c.L, got.data(), kept, got.size() * 4);
            if (got != want) {
                std::fprintf(stderr, "%s: other bits for two steps at once, %d of %d slots on the host\n", what, m, k);
                return false;
            }
        }
    }
    c.ops->release(0, kept, q4_mem::device);
    // The third layer is queued, which the host does not reach without the second: the card waits, until abort().
    s.set_slots(k / 2);
    for (int round = 0; round < 3; ++round) {
        c.inputs(1);
        s.begin(1);
        c.run(s, 0, 1);
        c.run(s, 2, 1);
        s.abort();
        std::vector<uint32_t> got((size_t) E), want((size_t) E);
        for (int m : {k / 2, 0}) {  // and the next step is right
            s.set_slots(m);
            s.begin(1);
            for (int i = 0; i < n_layer; ++i) {
                c.run(s, i, 1);
            }
            c.ops->copy(c.L, (m != 0 ? got : want).data(), c.of[0].out, got.size() * 4);
            s.end();
        }
        if (got != want) {
            std::fprintf(stderr, "%s: other bits in the step after one that was given up\n", what);
            return false;
        }
        s.set_slots(k / 2);
    }
    std::printf("%s: the same bits for 1, 2 and 8 inputs and every share, and for two steps at once; precision %d\n"
                "  a layer, one input, 0 to %d of its experts on the host's %d threads (their own time):",
                what, prec, k, s.pool().size());
    std::fflush(stdout);
    using clock = std::chrono::steady_clock;
    for (int m = 0; m <= k; ++m) {
        s.set_slots(m);
        const double        s0 = s.seconds();
        std::vector<double> us;
        for (int round = 0; round < 60; ++round) {
            c.inputs(1);
            const auto t0 = clock::now();
            s.begin(1);
            for (int i = 0; i < n_layer; ++i) {
                c.run(s, i, 1);
            }
            s.end();  // (first: it sleeps, and sync may keep a CPU thread busy that the experts need)
            c.ops->sync(c.L);
            us.push_back(std::chrono::duration<double, std::micro>(clock::now() - t0).count() / n_layer);
        }
        std::sort(us.begin(), us.end());
        std::printf(" %.0f (%.0f)", us[us.size() / 2], (s.seconds() - s0) * 1e6 / (double) (us.size() * n_layer));
    }
    std::printf(" us\n");
    std::fflush(stdout);
    return true;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::fprintf(stderr, "no CUDA device\n");
        return 77;
    }
    try {
        bool ok = true;
        ok      = check("UD-IQ2_XS", {{q4::T_IQ2_XS, q4::T_IQ2_S}, {q4::T_IQ2_S, q4::T_IQ3_XXS}}) && ok;
        ok      = check("UD-Q2_K_XL", {{q4::T_IQ3_XXS, q4::T_IQ3_S}, {q4::T_IQ3_XXS, q4::T_IQ4_XS}}) && ok;
        ok      = check("UD-Q3_K_XL", {{q4::T_IQ3_S, q4::T_Q4_K}, {q4::T_IQ4_XS, q4::T_Q4_K}}) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "shared experts on the card: %s\n", e.what());
        return 1;
    }
}
