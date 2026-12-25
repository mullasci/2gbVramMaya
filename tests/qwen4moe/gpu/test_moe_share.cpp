// Project Maya - qwen4moe
//
// test_moe_share.cpp - a layer's routed experts computed by the host and the card at the same time
// (q4_dev_moe_share.h, gpu/q4k_moe_share.h):
//   kernels    send and join against the sum written out here, for 1 to 33 inputs and every share of the host; the
//              card waits as long as the host takes; nothing beside the rows is written; what the launchers refuse
//   shared     q4_moe_share over three layers: whatever the host's share, the output is the one of all slots summed on
//              one side (q4_lane_fast, which test_lane_fast holds to the card's passes), step after step, and for two
//              steps at once
//   failures   an expert id out of range, a device that fails and a layer that is missing are thrown at the end of
//              their step, and a step given up half-way lets go the kernel that waits; the next step is right each time
//   models     small models on a card without room for the usual start: the same rows, tokens and drafts with none, a
//              part and all of a token's experts on the host, in prompt steps of up to 32 inputs, two at a time where
//              the host helps, and steps of 1 to 8; which starts share and which do not
//
// Emulation only: gpu_real/q4_real_moe_share.cu runs the kernels on a card. Run from the repository root.

#include "gpu/q4g_ctx.h"
#include "gpu/q4k_moe_share.h"

#include "q4_dev_forward.h"
#include "q4_dev_lane_fast.h"
#include "q4_dev_lane_fitq.h"
#include "q4_dev_moe_share.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_test_util.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

const q4_launch L{0, q4_queue_compute};

std::vector<float> filled(size_t n) {
    std::vector<float> v(n);
    std::memset(v.data(), 0x5a, n * sizeof(float));
    return v;
}

Q4T_CASE(kernels) {
    q4t::rng      r(0x4b1d);
    const int32_t E = 1040;  // (a second work-group with a few live threads)
    struct flag_line {
        alignas(64) uint32_t v = 0;
    };
    flag_line ready, done;
    uint32_t  count = 0;
    for (int32_t T : {1, 3, 8, 33}) {
        for (int32_t m : {1, 5, 8}) {
            const int32_t       k0 = 9, k = 8, ldx = E + 4, ldh = E + 8, ldo = E + 12;
            q4t::dev_buf<float> cur(q4t::normal_vec(r, (size_t) (T * ldx))), wts(q4t::normal_vec(r, (size_t) (T * k0)));
            q4t::dev_buf<float> rows(q4t::normal_vec(r, (size_t) (T * std::max(k - m, 1) * E)));
            q4t::dev_buf<float> sh(q4t::normal_vec(r, (size_t) (T * ldh))), out((size_t) (T * ldo));
            std::vector<int32_t> ids((size_t) (T * k0));
            for (int32_t & e : ids) {
                e = r.range(0, 255);
            }
            q4t::dev_buf<int32_t> sel(ids), h_sel(ids.size());
            q4t::dev_buf<float>   h_wts(ids.size()), h_x((size_t) (T * E)), h_sum((size_t) (T * E));
            const std::vector<float> sums = q4t::normal_vec(r, (size_t) (T * E));
            q4a_moe_share a{};
            a.T = T, a.n_embd = E, a.k0 = k0, a.k_il = k, a.m = m;
            a.sel = sel.p, a.wts = wts.p, a.cur = cur.p, a.ldx = ldx, a.rows = rows.p, a.sh = sh.p, a.ldh = ldh;
            a.out = out.p, a.ldo = ldo, a.count = &count;
            a.h_sel = h_sel.p, a.h_wts = h_wts.p, a.h_x = h_x.p, a.h_ready = &ready.v, a.h_sum = h_sum.p;
            a.h_done = &done.v;
            for (const bool shared : {true, false}) {
                a.sh = shared ? sh.p : nullptr;
                out.fill_bytes(0x5a);
                h_x.fill_bytes(0);
                h_sum.fill_bytes(0);
                const uint32_t    before = count;
                std::atomic<bool> right{false};
                std::thread       host([&] {  // the host: takes its time, then answers
                    while (__atomic_load_n(&ready.v, __ATOMIC_ACQUIRE) != before + 1) {
                        std::this_thread::yield();
                    }
                    bool ok = std::memcmp(h_sel.p, ids.data(), ids.size() * 4) == 0 &&
                              std::memcmp(h_wts.p, wts.p, ids.size() * 4) == 0;
                    for (int32_t t = 0; t < T; ++t) {
                        ok = ok && std::memcmp(h_x.p + t * E, cur.p + t * ldx, (size_t) E * 4) == 0;
                    }
                    right = ok;
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                    std::memcpy(h_sum.p, sums.data(), sums.size() * 4);
                    __atomic_store_n(&done.v, before + 1, __ATOMIC_RELEASE);
                });
                q4g_moe_share_send((q4g_stream_t) 0, a);
                q4g_moe_share_join((q4g_stream_t) 0, a);
                host.join();
                Q4T_CHECK(right.load(), "T %d, m %d: the host did not get the card's rows", T, m);
                Q4T_CHECK(count == before + 1, "T %d, m %d: count %u after %u", T, m, count, before);
                std::vector<float> want = filled((size_t) (T * ldo));
                for (int32_t t = 0; t < T; ++t) {
                    for (int32_t i = 0; i < E; ++i) {
                        float v = sums[(size_t) (t * E + i)];
                        for (int32_t j = m; j < k; ++j) {
                            v = q4x_fma(wts.p[t * k0 + j], rows.p[(t * (k - m) + j - m) * E + i], v);
                        }
                        want[(size_t) (t * ldo + i)] = shared ? v + sh.p[t * ldh + i] : v;
                    }
                }
                q4t::check_bits(std::to_string(T) + " inputs, " + std::to_string(m) + " of 8 slots on the host" +
                                    (shared ? "" : ", no shared expert"),
                                out.download(), want);
            }
        }
    }
    // join waits for its own count or a later one, also over the end of the numbers: a host that gives a step up goes
    // one further than its last answer, which the card may not have read
    for (const uint32_t n : {7u, 0xffffffffu}) {
        q4t::dev_buf<float> row(q4t::normal_vec(r, 32)), out(16);
        const float         w[1] = {1.0f};
        const int32_t       e[1] = {0};
        uint32_t            c1   = n;
        q4a_moe_share       a{};
        a.T = 1, a.n_embd = 16, a.k0 = 1, a.k_il = 1, a.m = 1, a.sel = e, a.wts = w, a.cur = row.p, a.ldx = 16;
        a.out = out.p, a.ldo = 16, a.count = &c1, a.h_sel = const_cast<int32_t *>(e), a.h_wts = const_cast<float *>(w);
        a.h_x = row.p, a.h_ready = &ready.v, a.h_sum = row.p + 16, a.h_done = &done.v;
        for (const uint32_t ahead : {0u, 1u}) {
            __atomic_store_n(&done.v, n - 1, __ATOMIC_RELEASE);
            std::atomic<bool> through{false};
            std::thread       card([&] {
                q4g_moe_share_join((q4g_stream_t) 0, a);
                through = true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            Q4T_CHECK(!through.load(), "count %u: join did not wait for the host", n);
            __atomic_store_n(&done.v, n + ahead, __ATOMIC_RELEASE);
            for (int ms = 0; ms < 2000 && !through.load(); ++ms) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            Q4T_CHECK(through.load(), "count %u: join still waits, the host is %u ahead", n, ahead);
            __atomic_store_n(&done.v, n, __ATOMIC_RELEASE);
            card.join();
        }
    }
    float         f[64] = {};
    int32_t       s8[8] = {};
    q4a_moe_share good{};
    good.T = 1, good.n_embd = 16, good.k0 = 8, good.k_il = 8, good.m = 3;
    good.sel = s8, good.wts = f, good.count = &count;
    float * const f16 = f + (16 - (uintptr_t) f % 16) % 16 / 4;
    good.cur = f16, good.ldx = 16, good.rows = f16, good.out = f16, good.ldo = 16;
    good.h_sel = s8, good.h_wts = f, good.h_x = f16, good.h_ready = &ready.v, good.h_sum = f16, good.h_done = &done.v;
    Q4T_CHECK(q4a_moe_share_why(good).empty(), "good arguments refused: %s", q4a_moe_share_why(good).c_str());
    const std::pair<const char *, void (*)(q4a_moe_share &)> bad[] = {
        {"no inputs", [](q4a_moe_share & a) { a.T = 0; }},
        {"too many inputs", [](q4a_moe_share & a) { a.T = q4a_moe_share_most + 1; }},
        {"rows of 18 values", [](q4a_moe_share & a) { a.n_embd = 18; }},
        {"nothing for the host", [](q4a_moe_share & a) { a.m = 0; }},
        {"more than all", [](q4a_moe_share & a) { a.m = 9; }},
        {"no flag", [](q4a_moe_share & a) { a.h_done = nullptr; }},
        {"no rows of the card's slots", [](q4a_moe_share & a) { a.rows = nullptr; }},
        {"input rows off a 16-byte boundary", [](q4a_moe_share & a) { a.cur += 1; }},
        {"output rows too close", [](q4a_moe_share & a) { a.ldo = 12; }},
        {"a shared expert of an odd stride", [](q4a_moe_share & a) { a.sh = a.cur, a.ldh = 18; }},
    };
    for (const auto & b : bad) {
        q4a_moe_share a = good;
        b.second(a);
        int threw = 0;
        for (auto * launch : {&q4g_moe_share_join, &q4g_moe_share_send}) {
            try {
                launch((q4g_stream_t) 0, a);
            } catch (const q4::error &) {
                ++threw;
            }
            done.v = count;  // (a join that is let through by mistake does not wait)
        }
        Q4T_CHECK(threw == 2, "%s: accepted", b.first);
    }
}

// Three layers of six experts, and what a step over them gives: `out` per layer.
struct world {
    static constexpr int32_t E = 256, ff = 256, ne = 6, k = 8, k0 = 8, n_layer = 3, most = 21;  // (inputs of a step)
    std::unique_ptr<q4_dev_ops>             ops;
    std::vector<std::vector<uint8_t>>       store;
    std::vector<q4_moe_share::layer>        layers;
    std::vector<q4t::dev_buf<float>>        cur, wts, rows, sh, out;
    std::vector<q4t::dev_buf<int32_t>>      sel;

    // `same`: the layers of another one, with inputs and outputs of its own
    explicit world(q4t::rng & r, const world * same = nullptr) :
        ops(q4::make_gpu_dev_ops(q4::gpu_backend_options())) {
        if (same != nullptr) {
            layers = same->layers;
        }
        for (int32_t i = 0; i < (same == nullptr ? n_layer : 0); ++i) {
            q4_moe_share::layer y;
            y.il        = 2 * i + 1;  // (planned layers need not follow each other)
            y.gu_type   = i == 1 ? q4::T_IQ2_S : q4::T_IQ2_XS;
            y.down_type = i == 1 ? q4::T_IQ3_XXS : q4::T_IQ2_S;
            for (auto * at : {&y.gate, &y.up, &y.down}) {
                const uint32_t type = at == &y.down ? y.down_type : y.gu_type;
                const uint64_t rb   = q4::row_bytes(type, 256);
                for (int32_t e = 0; e < ne; ++e) {
                    std::vector<uint8_t> b((size_t) (rb * 256));
                    for (auto & v : b) {
                        v = (uint8_t) r.u32();
                    }
                    for (uint64_t row = 0; row < 256; ++row) {
                        const uint16_t d = (uint16_t) (0x1c00 + r.range(0, 0x7ff));
                        std::memcpy(&b[(size_t) (row * rb)], &d, 2);
                    }
                    store.push_back(std::move(b));
                    at->push_back(store.back().data());
                }
            }
            layers.push_back(std::move(y));
        }
        for (int32_t i = 0; i < n_layer; ++i) {
            for (auto * v : {&cur, &wts, &rows, &sh, &out}) {
                v->emplace_back((size_t) (most * k * E));
            }
            sel.emplace_back((size_t) (most * k0));
        }
    }
    void inputs(q4t::rng & r) {
        for (int32_t i = 0; i < n_layer; ++i) {
            for (auto * v : {&cur, &wts, &sh}) {
                (*v)[(size_t) i].upload(q4t::normal_vec(r, (*v)[(size_t) i].n));
            }
            for (size_t j = 0; j < sel[(size_t) i].n; ++j) {
                sel[(size_t) i].p[j] = r.range(0, ne - 1);
            }
        }
    }
    q4_moe_share::sizes sizes() const {
        q4_moe_share::sizes z;
        z.T_max = most, z.k0 = k0, z.k_il = k, z.n_embd = E, z.n_ff = ff, z.prec = 1, z.threads = 3;
        return z;
    }
    // one slot after the other, or all of them, with the lane alone
    void lane(int32_t i, int32_t T, int32_t j0, int32_t n, bool weighted, float * y, int64_t ys) const {
        const q4_moe_share::layer & l = layers[(size_t) i];
        q4_lane_fast_layer          h;
        h.gu_type = l.gu_type, h.down_type = l.down_type, h.n_embd = E, h.n_ff = ff, h.n_expert = ne;
        h.gate = l.gate.data(), h.up = l.up.data(), h.down = l.down.data();
        q4_lane_fast             f(E, ff, T * n);
        const std::vector<float> one((size_t) (T * k0), 1.0f);
        q4_lane_fast_step        s;
        s.T = T, s.k = n, s.x = cur[(size_t) i].p, s.xs = E, s.sel = sel[(size_t) i].p + j0, s.ls = k0;
        s.wts = weighted ? wts[(size_t) i].p + j0 : one.data(), s.lw = k0, s.y = y, s.ys = ys;
        f.run(h, 1, s, nullptr);
    }
    q4a_moe_share args(const q4_moe_share & s, int32_t i, int32_t T, int32_t which = 0) const {
        q4a_moe_share a{};
        s.memory(layers[(size_t) i].il, which, a);
        a.T = T, a.n_embd = E, a.k0 = k0, a.k_il = k, a.m = s.slots(layers[(size_t) i].il, T, which);
        a.sel = sel[(size_t) i].p, a.wts = wts[(size_t) i].p, a.cur = cur[(size_t) i].p, a.ldx = E;
        a.rows = rows[(size_t) i].p, a.sh = sh[(size_t) i].p, a.ldh = E, a.out = out[(size_t) i].p, a.ldo = E;
        return a;
    }
    // what the forward queues for a layer: up to where the card waits for the host, and that
    void card_first(const q4_moe_share & s, int32_t i, int32_t T, int32_t which) const {
        const q4a_moe_share a = args(s, i, T, which);
        q4g_moe_share_send((q4g_stream_t) 0, a);
        const int32_t own = k - a.m;
        for (int32_t j = 0; j < own; ++j) {
            lane(i, T, a.m + j, 1, false, const_cast<float *>(a.rows) + j * E, own * E);
        }
    }
    void card(const q4_moe_share & s, int32_t i, int32_t T) const {
        card_first(s, i, T, 0);
        q4g_moe_share_join((q4g_stream_t) 0, args(s, i, T));
    }
    bool right(int32_t T, const std::string & what) const {
        bool ok = true;
        for (int32_t i = 0; i < n_layer; ++i) {
            std::vector<float> want((size_t) (T * E)), got((size_t) (T * E));
            lane(i, T, 0, k, true, want.data(), E);
            for (size_t j = 0; j < want.size(); ++j) {
                want[j] = want[j] + sh[(size_t) i].p[j];
            }
            std::memcpy(got.data(), out[(size_t) i].p, got.size() * sizeof(float));
            ok = q4t::check_bits(what + ", layer " + std::to_string(i), got, want) && ok;
        }
        return ok;
    }
};

// The memory and events of the test device, which can fail: from then on its events throw, as those of a card do.
class failing_ops final : public q4g_ops_base {
  public:
    failing_ops() : q4g_ops_base(std::vector<int>()) {}
    bool event_done(int ev) override {
        if (failed) {
            throw q4::error("the device has failed");
        }
        return q4g_ops_base::event_done(ev);
    }
    bool failed = false;
#define Q4T_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error(#name ": not in this test"); }
    Q4_DEV_FAMILIES(Q4T_STUB)
#undef Q4T_STUB
};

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

Q4T_CASE(shared) {
    if (!have_lane()) {
        return;
    }
    q4t::rng     r(0x77a1);
    const world  w0(r);
    world &      w = const_cast<world &>(w0);
    q4_moe_share s(*w.ops, L, w.sizes(), w.layers);
    Q4T_CHECK(s.slots(1, 1) == 0, "slots of a layer without an open step");
    for (int32_t m0 : {0, 1, 4, 7, 8, 3}) {
        s.set_slots(m0, 8 - m0);  // (a prompt's steps have a share of their own)
        for (int32_t T : {1, 2, 8, 9, world::most}) {
            const int32_t m = T > 8 ? 8 - m0 : m0;
            w.inputs(r);
            s.begin(T);
            Q4T_CHECK(s.slots(1, T) == m && s.slots(2, T) == 0 && s.slots(99, T) == 0 && s.slots(-1, T) == 0 &&
                          s.slots(1, T + 1) == 0,
                      "m %d, T %d: the layers' slots", m, T);
            if (m > 0) {
                for (int32_t i = 0; i < world::n_layer; ++i) {
                    w.card(s, i, T);
                }
            }
            s.end();
            if (m > 0) {
                w.right(T, std::to_string(m) + " of 8 slots on the host, " + std::to_string(T) + " inputs");
            }
        }
    }
    Q4T_CHECK(s.served() == 5 * 5 * world::n_layer && s.seconds() > 0.0, "%llu layers served",
              (unsigned long long) s.served());
    // two steps at once: the card is in the next layer of one before the other's is joined, as in q4_dev_forward_pair
    world               w1(r, &w);
    const world * const h[2] = {&w, &w1};
    uint64_t            n    = 0;
    for (int32_t m0 : {8, 3, 8}) {
        s.set_slots(m0);
        for (const auto & t : {std::make_pair(9, 9), std::make_pair(world::most, 10), std::make_pair(1, 2)}) {
            const int32_t T[2] = {t.first, t.second};
            w.inputs(r);
            w1.inputs(r);
            s.begin(T[0], T[1]);
            Q4T_CHECK(s.slots(1, T[0], 0) == m0 && s.slots(1, T[1], 1) == m0 && s.slots(1, T[1] + 1, 1) == 0,
                      "m %d, T %d and %d: the layers' slots", m0, T[0], T[1]);
            for (int32_t i = 0; i <= world::n_layer; ++i) {
                for (int32_t which = 0; which < 2; ++which) {
                    if (i > 0) {
                        q4g_moe_share_join((q4g_stream_t) 0, h[which]->args(s, i - 1, T[which], which));
                    }
                    if (i < world::n_layer) {
                        h[which]->card_first(s, i, T[which], which);
                    }
                }
            }
            s.end();
            Q4T_CHECK(s.slots(1, T[0], 0) == 0 && s.slots(1, T[1], 1) == 0, "steps of %d and %d: open after their end",
                      T[0], T[1]);
            for (int32_t which = 0; which < 2; ++which) {
                const std::string what = std::to_string(m0) + " of 8 slots on the host, step " + std::to_string(which);
                h[which]->right(T[which], what + " of " + std::to_string(T[0]) + " + " + std::to_string(T[1]) + " inputs");
            }
            ++n;
        }
    }
    Q4T_CHECK(s.served() == (5 * 5 + 2 * n) * world::n_layer, "%llu layers served, %llu steps two at a time",
              (unsigned long long) s.served(), (unsigned long long) n);
    w.inputs(r);  // (one step after them)
    s.begin(2);
    Q4T_CHECK(s.slots(1, 2, 1) == 0, "a second step where there is one");
    for (int32_t i = 0; i < world::n_layer; ++i) {
        w.card(s, i, 2);
    }
    s.end();
    w.right(2, "a step after two at once");
}

Q4T_CASE(failures) {
    if (!have_lane()) {
        return;
    }
    q4t::rng     r(0x90c3);
    world        w(r);
    q4_moe_share s(*w.ops, L, w.sizes(), w.layers);
    s.set_slots(5);
    auto good_step = [&](const char * what) {
        w.inputs(r);
        s.begin(1);
        for (int32_t i = 0; i < world::n_layer; ++i) {
            w.card(s, i, 1);
        }
        s.end();
        w.right(1, what);
    };
    good_step("a first step");
    // an id that is no expert, in the host's part of the second layer
    w.inputs(r);
    s.begin(1);
    w.card(s, 0, 1);
    w.sel[1].p[2] = world::ne;
    q4a_moe_share a = w.args(s, 1, 1);
    q4g_moe_share_send((q4g_stream_t) 0, a);
    q4g_moe_share_join((q4g_stream_t) 0, a);
    w.card(s, 2, 1);
    std::string why;
    try {
        s.end();
    } catch (const q4::error & e) {
        why = e.what();
    }
    Q4T_CHECK(why.find("expert 6 of 6") != std::string::npos, "an expert out of range: '%s'", why.c_str());
    good_step("after an error of the host");
    // given up after the first layer
    w.inputs(r);
    s.begin(1);
    w.card(s, 0, 1);
    s.abort();
    good_step("after a step given up");
    // given up while the card waits: for the third layer, which the host does not reach without the second
    w.inputs(r);
    s.begin(1);
    w.card(s, 0, 1);
    const q4a_moe_share c = w.args(s, 2, 1);
    std::atomic<bool>   through{false};
    std::thread         card([&] {
        q4g_moe_share_send((q4g_stream_t) 0, c);
        q4g_moe_share_join((q4g_stream_t) 0, c);
        through = true;
    });
    while (__atomic_load_n(c.h_ready, __ATOMIC_ACQUIRE) == __atomic_load_n(c.h_done, __ATOMIC_ACQUIRE)) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Q4T_CHECK(!through.load(), "the card did not wait for the host");
    s.abort();
    card.join();
    Q4T_CHECK(through.load(), "the card still waits");
    good_step("after the card was let go");
    s.abort();  // (no step is open)
    good_step("after an abort of nothing");
    // two steps at once, given up after the first one's first layer (the host waits for the second's) and in the second
    // layer of both, sent but not joined
    world               w1(r, &w);
    const world * const h[2] = {&w, &w1};
    for (int sent : {1, 4}) {
        w.inputs(r);
        w1.inputs(r);
        s.begin(2, 1);
        for (int i = 0; i < sent; ++i) {
            const int32_t which = i % 2, layer = i / 2;
            if (layer > 0) {
                q4g_moe_share_join((q4g_stream_t) 0, h[which]->args(s, layer - 1, 2 - which, which));
            }
            h[which]->card_first(s, layer, 2 - which, which);
        }
        s.abort();
        Q4T_CHECK(s.slots(1, 2, 0) == 0 && s.slots(1, 1, 1) == 0, "two steps given up: still open");
        good_step("after two steps given up");
    }
    // ... and while the card waits for a layer of the second one, which the host does not reach
    w.inputs(r);
    w1.inputs(r);
    s.begin(2, 1);
    w.card_first(s, 0, 2, 0);
    const q4a_moe_share c2 = w1.args(s, 2, 1, 1);
    through                = false;
    std::thread card2([&] {
        q4g_moe_share_send((q4g_stream_t) 0, c2);
        q4g_moe_share_join((q4g_stream_t) 0, c2);
        through = true;
    });
    while (__atomic_load_n(c2.h_ready, __ATOMIC_ACQUIRE) == __atomic_load_n(c2.h_done, __ATOMIC_ACQUIRE)) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Q4T_CHECK(!through.load(), "the card did not wait for the host in the second step");
    s.abort();
    card2.join();
    good_step("after the card was let go in the second step");
    for (const auto & t : {std::make_pair(0, 1), std::make_pair(world::most + 1, 1), std::make_pair(1, world::most + 1),
                           std::make_pair(1, -1)}) {
        bool threw = false;
        try {
            s.begin(t.first, t.second);
        } catch (const q4::error &) {
            threw = true;
        }
        Q4T_CHECK(threw, "a step of %d and %d inputs: accepted", t.first, t.second);
        s.abort();
    }
    good_step("after steps that were refused");
    // the device fails after the first layer: it will never send the second, for which the host waits
    {
        failing_ops  ops;
        q4_moe_share x(ops, L, w.sizes(), w.layers);
        x.set_slots(5);
        const std::pair<const char *, const char *> cases[] = {
            {"a device that fails", "the device has failed"},
            {"a step without its last layers", "the host waits for a layer"},
            {"a whole step", ""},
            {"a device that fails before the next step", "the device has failed"},
            {"another whole step", ""},
        };
        for (const auto & c1 : cases) {
            const std::string what = c1.first, must = c1.second;
            w.inputs(r);
            x.begin(1);
            for (int32_t i = 0; i < (must.empty() ? world::n_layer : 1); ++i) {
                w.card(x, i, 1);
            }
            ops.failed = what.find("fails") != std::string::npos;
            why.clear();
            try {
                if (what.find("next step") != std::string::npos) {
                    x.begin(1);
                } else {
                    x.end();
                }
            } catch (const q4::error & e) {
                why = e.what();
            }
            ops.failed = false;
            Q4T_CHECK(must.empty() ? why.empty() : why.find(must) != std::string::npos, "%s: '%s'", what.c_str(),
                      why.c_str());
            Q4T_CHECK(ops.live_events() == 0, "%s: %d events left", what.c_str(), ops.live_events());
            if (must.empty()) {
                w.right(1, what);
            } else {
                x.abort();
            }
        }
    }

    q4_moe_share::sizes z = w.sizes();
    auto refused = [&](const char * what, const q4_moe_share::sizes & y, std::vector<q4_moe_share::layer> l) {
        bool threw = false;
        try {
            q4_moe_share x(*w.ops, L, y, std::move(l));
        } catch (const q4::error &) {
            threw = true;
        }
        Q4T_CHECK(threw, "%s: accepted", what);
    };
    refused("no layers", z, {});
    z.T_max = q4a_moe_share_most + 1;
    refused("steps of too many inputs", z, w.layers);
    z      = w.sizes();
    z.prec = 0;
    refused("no precision", z, w.layers);
    std::vector<q4_moe_share::layer> l = w.layers;
    l[1].down_type                     = q4::T_F16;
    refused("a layer of a type without a kernel", w.sizes(), l);
    l = w.layers;
    l[2].up.pop_back();
    refused("a table that is too short", w.sizes(), l);
}

// ----------------------------------------------------------------------------------------------------------------
// whole models

struct text {
    std::vector<float>   rows;
    std::vector<int32_t> toks;
};

int32_t top(const float * r, int64_t V) {
    return (int32_t) (std::max_element(r, r + V) - r);
}

// a prompt of which every row is asked for, single tokens, windows of 3 and 8 inputs, single tokens again, then prompts
// of which only the last row is: steps of 64 and 26 at once, and, up to a restore point and after it, 64 and then 6 (too
// few for two at once) and 11
text talk(q4::backend & b, int64_t V) {
    text          o;
    const int32_t s = b.seq_new();
    auto append = [&](const std::vector<int32_t> & t, bool all, int64_t snap = 0) {
        q4::seq_input in;
        in.n      = (int64_t) t.size();
        in.tokens = t.data();
        q4::append_options ao;
        std::vector<float> r;
        ao.logits     = all ? q4::logits_mode::all : q4::logits_mode::last;
        ao.logits_out = &r;
        if (snap > 0) {
            ao.snap_at = {b.seq_len(s) + snap};
        }
        for (const q4::restore_point & x : b.append(s, in, ao).snaps) {
            b.rp_free(x.id);
        }
        o.rows.insert(o.rows.end(), r.begin(), r.end());
        return top(r.data() + r.size() - (size_t) V, V);
    };
    std::vector<int32_t> p;
    for (int i = 0; i < 41; ++i) {
        p.push_back((int32_t) ((i * 7919 + 13) % V));
    }
    int32_t t = append(p, true);
    for (int k = 0; k < 3; ++k) {
        o.toks.push_back(t);
        t = append({t}, false);
    }
    for (int n : {3, 8}) {
        p.resize((size_t) n);
        p[0] = t;
        t    = append(p, true);
    }
    for (int k = 0; k < 2; ++k) {
        o.toks.push_back(t);
        t = append({t}, false);
    }
    p.resize(11, t);
    o.toks.push_back(append(p, true));
    for (const std::pair<int, int> & n : {std::make_pair(90, 0), {81, 70}}) {
        p.clear();
        for (int i = 0; i < n.first; ++i) {
            p.push_back((int32_t) ((i * 104729 + 5 * n.first + t) % V));
        }
        t = append(p, false, n.second);
        for (int k = 0; k < 2; ++k) {
            o.toks.push_back(t);
            t = append({t}, false);
        }
    }
    b.seq_free(s);
    return o;
}

// a room (in MiB) in which this model gets the small card's start
uint64_t small_room(const q4::model & m, q4::gpu_backend_options go, uint64_t free0) {
    go.vram_reserve_given = true;
    for (uint64_t mib = 104; mib > 0; mib -= 8) {
        go.vram_reserve = free0 - (mib << 20);
        try {
            if (q4::make_gpu_backend(m, go)->info().description.find("small card") != std::string::npos) {
                return mib;
            }
        } catch (const q4::error &) {
            break;
        }
    }
    return 0;
}

Q4T_CASE(models) {
    if (!have_lane()) {
        return;
    }
    setenv("Q4_EMU_DISCRETE", "1", 1);
    setenv("MAYA_Q4_GPU_EXPERTS_VRAM", "0", 1);  // (these models' experts would fit the smallest card)
    struct one {
        const char *              name;
        std::vector<const char *> talks, starts;  // the settings a text is written with, and those only started with
    };
    // (the last one has layers of a type the host has no kernel for)
    const one runs[] = {{"q4tiny-wide-IQ4_XS", {"gpu", "1", "cpu", ""}, {"auto", "nonsense", "9"}},
                        {"q4tiny-conv-IQ4_XS", {"gpu", "1"}, {}},
                        {"q4tiny-wide-Q4_K_M", {}, {"gpu", "cpu", "auto"}}};
    for (const one & run : runs) {
        const std::string name = run.name, path = "bench/qwen4moe/" + name + ".gguf";
        const bool        can = name.find("IQ4_XS") != std::string::npos;
        if (Q4_EMU_WARP != 32 && &run == &runs[1]) {
            continue;
        }
        if (!std::ifstream(path)) {
            std::printf("  not run: no %s\n", path.c_str());
            continue;
        }
        const std::unique_ptr<q4::model> m = q4::model::load(path);
        q4::gpu_backend_options          go;
        go.n_ctx             = 512;
        go.n_seq_max         = 1;
        go.kv_type           = "f16";
        const uint64_t free0 = q4::make_gpu_dev_ops(go)->info(0).mem_free, mib = small_room(*m, go, free0);
        Q4T_CHECK(mib > 0, "%s: no small card's start", run.name);
        if (mib == 0) {
            continue;
        }
        const q4::gpu_backend_options roomy = go;
        go.vram_reserve_given               = true;
        go.vram_reserve                     = free0 - (mib << 20);
        text want;
        auto start = [&](const std::string & share) {
            setenv("MAYA_Q4_GPU_RAM_EXPERTS", share.c_str(), 1);
            auto              b    = q4::make_gpu_backend(*m, go);
            const std::string said = b->info().description;
            if (said.find("unpinned") != std::string::npos) {
                return std::unique_ptr<q4::backend>();
            }
            const std::string must = share == "gpu" ? "ready"
                                     : !can         ? "read by the GPU (q4_dev_moe_share: layer"
                                     : share == "1" ? "1 of the 2 experts of a token are computed on the CPU"
                                     : share == "cpu" || share == "9"
                                         ? "2 of the 2 experts of a token are computed on the CPU"
                                         : "(measured: ";
            const bool on = said.find("of a token are computed on the CPU") != std::string::npos;
            Q4T_CHECK(share == "gpu" ? !on : said.find(must) != std::string::npos && on == (can && on),
                      "%s, RAM_EXPERTS=%s: %s", run.name, share.c_str(), said.c_str());
            return b;
        };
        bool here = true;
        for (const char * share : run.talks) {
            const auto b = start(share);
            here         = b != nullptr;
            if (!here) {
                break;
            }
            const text got = talk(*b, m->hp().n_vocab);
            if (want.rows.empty()) {
                want = got;
            }
            Q4T_CHECK(got.toks == want.toks, "%s, RAM_EXPERTS=%s: other tokens", run.name, share);
            q4t::check_bits(name + ", RAM_EXPERTS=" + share, got.rows, want.rows);
        }
        for (const char * share : run.starts) {
            here = here && start(share) != nullptr;
        }
        if (!here) {
            std::printf("  not run: experts in RAM are not pinned here (WSL), and so not shared\n");
            break;
        }
        if (can) {
            setenv("MAYA_Q4_GPU_RAM_EXPERTS", "cpu", 1);
            go.repeatable = true;
            for (const q4::gpu_backend_options & o : {go, roomy}) {
                Q4T_CHECK(q4::make_gpu_backend(*m, o)->info().description.find("computed on the CPU") ==
                              std::string::npos,
                          "%s: shared %s", run.name, o.repeatable ? "with --repeatable" : "on a card with room");
            }
        }
    }
    unsetenv("MAYA_Q4_GPU_RAM_EXPERTS");
    unsetenv("MAYA_Q4_GPU_EXPERTS_VRAM");
    unsetenv("Q4_EMU_DISCRETE");
}

}  // namespace

int main(int argc, char ** argv) {
#if Q4_EMU_WARP == 32  // the experts' codes at precision 1, as on a CUDA card; elsewhere at the emulation's 2
    const uint32_t at_2 = q4_fast_default & ~(uint32_t) (q4fast_experts | q4fast_head);
    setenv("MAYA_Q4_GPU_FASTP2", std::to_string(at_2).c_str(), 1);
#endif
    return q4t::run(argc, argv, "test_moe_share");
}
