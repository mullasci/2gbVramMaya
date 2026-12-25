// Project Maya - qwen4moe
//
// What reads the KV pages of a QSA layer 16 bytes at a time, on the card: with the pages in host memory, where every
// load is a trip over the bus, and with the pages on the card.
//   - The indexer's scores and picks (q4g_qsa_select_rows, gpu/q4k_qsa_rows.h) against q4g_qsa_select, whose bits they
//     have to have.
//   - The attention of 1 to 8 tokens (q4g_attn_rows, gpu/q4k_attn_rows.h) against q4g_attn_fast, likewise.
//   - On Pascal the picks of a prompt step (q4g_qsa_select_pf, gpu/q4k_qsa_p4.h) for FP16 and Q8_0 keys against the
//     same scores computed here on the host, in the kernel's order of additions, bit for bit.
// Contexts of up to 131,072 tokens at the sizes of the real model. It prints the times, which the backend's choice
// rests on (q4g_backend.cu qsa_score and attn).
#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4g_p4.h"
#include "q4k_attn_rows.h"
#include "q4k_qsa_rows.h"

#include "q4_gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <vector>

namespace {

constexpr int nkv = 2, nh = 16, hd = 256, kp = 4, pc = 256, top = 512, ih = 4, idim = 128;  // Qwen4's
constexpr int    cells_max = 131072, pages = cells_max / pc, T_max = 64, pools_max = cells_max / kp;
constexpr size_t plane = (size_t) pc * nkv * hd * 2;  // a page's K rows, or its V rows
constexpr size_t page  = 2 * plane + (size_t) (pc / kp) * idim * 2;

template <class T> struct memory {  // on the card, or pinned in host memory
    T *  p = nullptr;
    bool host;
    explicit memory(size_t n, bool pinned = false) : host(pinned) {
        if (host) {
            Q4G_CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
        } else {
            Q4G_CHECK(cudaMalloc(&p, n * sizeof(T)));
        }
    }
    ~memory() { (void) (host ? cudaFreeHost(p) : cudaFree(p)); }
    memory(const memory &) = delete;
    memory & operator=(const memory &) = delete;
};
template <class T> void put(T * to, const std::vector<T> & v) {
    Q4G_CHECK(cudaMemcpy(to, v.data(), v.size() * sizeof(T), cudaMemcpyDefault));
}
template <class T> std::vector<T> get(const T * from, size_t n) {
    std::vector<T> v(n);
    Q4G_CHECK(cudaMemcpy(v.data(), from, n * sizeof(T), cudaMemcpyDefault));
    return v;
}
void spoil(void * p, size_t bytes) { Q4G_CHECK(cudaMemset(p, 0x5a, bytes)); }

uint32_t rnd() {
    static uint64_t s = 88172645463325252ull;
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return (uint32_t) (s >> 32);
}
float small() { return (float) ((int) (rnd() % 2001) - 1000) / 1000.0f; }

float widened(uint16_t h) {  // an FP16
    const int e = h >> 10 & 31, m = h & 1023;
    return std::ldexp((float) (e == 0 ? m : 1024 + m), e == 0 ? -24 : e - 25) * (h >= 32768 ? -1.0f : 1.0f);
}

template <class F> double ms(const F & f) {
    double best = 1e30;
    for (int i = 0; i < 3; ++i) {
        Q4G_CHECK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        f();
        Q4G_CHECK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

struct card {
    memory<uint8_t>      kv{pages * page, true}, rec{sizeof(q4_step)};
    memory<int32_t>      tab{pages}, picks{(size_t) T_max * top}, n_sel{T_max};
    memory<float>        q{(size_t) T_max * nh * hd}, gate{(size_t) T_max * nh * hd}, iq{(size_t) T_max * ih * idim};
    memory<float>        out{(size_t) 8 * nh * hd}, part{(size_t) 8 * nh * q4a_attn_slots * (hd + 2)};
    int                  ld = q4a_kpool_pad(pools_max);
    memory<float>        score{(size_t) q4a_attn_ta * ld};
    std::vector<int32_t> order;  // the pages of a sequence's blocks of cells: any order
    std::vector<float>   hiq;
    bool                 ok = true;

    card() {
        uint16_t * const h = reinterpret_cast<uint16_t *>(kv.p);
        const size_t     n = pages * page / 2, first = (size_t) 1 << 22;
        for (size_t i = 0; i < first; ++i) {  // FP16 of up to +-1, of any size
            h[i] = (uint16_t) ((rnd() & 0x83ffu) | ((8 + rnd() % 7) << 10));
        }
        for (size_t at = first; at < n; at += first - 17) {
            std::memcpy(h + at, h, std::min(first, n - at) * 2);
        }
        for (int i = 0; i < pages; ++i) {
            order.push_back((i * 7 + 3) % pages);
        }
        put(tab.p, order);
        std::vector<float> v((size_t) T_max * nh * hd);
        for (memory<float> * m : {&q, &gate}) {
            for (float & x : v) {
                x = small() * (m == &q ? 4.0f : 1.0f);
            }
            put(m->p, v);
        }
        hiq.resize((size_t) T_max * ih * idim);
        for (float & x : hiq) {
            x = small();
        }
        put(iq.p, hiq);
    }

    q4_step step(int n0, int T) {
        q4_step st{};
        st.T = T, st.n0 = n0, st.slot = 0, st.n_pools = (n0 + T) / kp, st.pool0 = n0 / kp;
        Q4G_CHECK(cudaMemcpy(rec.p, &st, sizeof(st), cudaMemcpyHostToDevice));
        return st;
    }
    q4a_seq seq(int T) const {
        q4a_seq s{};
        s.step = reinterpret_cast<const q4_step *>(rec.p), s.rec = rec.p, s.T_cap = T;
        return s;
    }
    q4a_kv view(uint8_t * at) const {
        q4a_kv v{};
        v.pages = at, v.page_bytes = page, v.page_cells = pc, v.page_tab = tab.p, v.max_pages = pages;
        v.k_off = 0, v.v_off = plane, v.kp_off = 2 * plane, v.kv_type = q4a_kv_f16;
        v.nkv = nkv, v.hd = hd, v.n_ctx = cells_max;
        return v;
    }
    q4a_qsa_sel sel(int T, uint8_t * at) const {
        q4a_qsa_sel a{};
        a.seq = seq(T), a.kv = view(at), a.iq = iq.p, a.ih = ih, a.idim = idim, a.kp = kp, a.top_k = top * kp;
        a.wgt = 1.0f / std::sqrt((float) idim), a.score = score.p, a.ld_score = ld, a.pools = picks.p, a.ld_pools = top;
        a.n_sel = n_sel.p;
        return a;
    }
    void differ(const char * what, int n0, int T, const char * where, size_t n, size_t of) {
        if (n != 0) {
            std::fprintf(stderr, "%s, %d tokens behind %d, pages %s: %zu of %zu values differ\n", what, T, n0, where, n,
                         of);
            ok = false;
        }
    }
    template <class T> static size_t others(const std::vector<T> & a, const std::vector<T> & b) {
        size_t n = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
        }
        return n;
    }

    void scores(int n0, int T, uint8_t * at, const char * where) {
        (void) step(n0, T);
        const q4a_qsa_sel    a = sel(T, at);
        std::vector<float>   s[2];
        std::vector<int32_t> p[2], n[2];
        for (int rows = 0; rows < 2; ++rows) {
            spoil(score.p, (size_t) q4a_attn_ta * ld * 4), spoil(picks.p, (size_t) T * top * 4), spoil(n_sel.p, T * 4u);
            rows != 0 ? q4g_qsa_select_rows(nullptr, a, pools_max) : q4g_qsa_select(nullptr, a, pools_max);
            s[rows] = get(score.p, (size_t) q4a_attn_ta * ld);
            p[rows] = get(picks.p, (size_t) T * top), n[rows] = get(n_sel.p, (size_t) T);
        }
        differ("scores", n0, T, where, others(s[0], s[1]), s[0].size());
        differ("picks", n0, T, where, others(p[0], p[1]) + others(n[0], n[1]), p[0].size());
        if (T == 1) {
            const double x = ms([&] { q4g_qsa_select(nullptr, a, pools_max); });
            const double y = ms([&] { q4g_qsa_select_rows(nullptr, a, pools_max); });
            std::printf("%6d tokens, pages %-11s: the picks of a token %7.3f ms, 16 bytes at a time %6.3f ms\n", n0 + T,
                        where, x, y);
        }
    }

    void attention(int n0, int T, uint8_t * at, const char * where) {
        (void) step(n0, T);
        std::vector<int32_t> l((size_t) T_max * top), c((size_t) T_max);
        for (int t = 0; t < T; ++t) {  // any pools, ascending
            const int all = (n0 + t + 1) / kp;
            c[(size_t) t] = std::min(all, top);
            std::vector<int32_t> p((size_t) all);
            std::iota(p.begin(), p.end(), 0);
            for (int i = 0; all > top && i < top; ++i) {
                std::swap(p[(size_t) i], p[(size_t) (i + (int) (rnd() % (uint32_t) (all - i)))]);
            }
            std::sort(p.begin(), p.begin() + c[(size_t) t]);
            std::copy(p.begin(), p.begin() + c[(size_t) t], l.begin() + (size_t) t * top);
        }
        put(picks.p, l), put(n_sel.p, c);
        q4a_attn a{};
        a.seq = seq(T), a.kv = view(at), a.q = q.p, a.gate = gate.p, a.nh = nh, a.scale = 1.0f / 16.0f, a.kp = kp;
        a.pools = picks.p, a.ld_pools = top, a.n_sel = n_sel.p, a.ns_max = q4a_attn_ns(top * kp + kp - 1);
        a.part = part.p, a.out = out.p;
        std::vector<float> o[2];
        for (int rows = 0; rows < 2; ++rows) {
            spoil(out.p, (size_t) 8 * nh * hd * 4);
            rows != 0 ? q4g_attn_rows(nullptr, a) : q4g_attn_fast(nullptr, a);
            o[rows] = get(out.p, (size_t) 8 * nh * hd);
        }
        differ("attention", n0, T, where, others(o[0], o[1]), (size_t) T * nh * hd);
        if (T == 1) {
            const double x = ms([&] { q4g_attn_fast(nullptr, a); }), y = ms([&] { q4g_attn_rows(nullptr, a); });
            std::printf("%6d tokens, pages %-11s: the attention of a token %6.3f ms, 16 bytes at a time %6.3f ms\n",
                        n0 + T, where, x, y);
        }
    }

    // a prompt step's scores and picks against the host's
    void prompt(int n0, int T, uint8_t * at, const char * where, bool q8) {
        const q4_step st = step(n0, T);
        q4a_qsa_sel   a  = sel(T, at);
        a.kv.kv_type     = q8 ? q4a_kv_q8_0 : q4a_kv_f16;  // (any bytes are Q8_0 values, only their factors matter)
        if (!q4g_qsa_tc_supported(a)) {
            throw q4::error("no such kernel on this device");
        }
        spoil(score.p, (size_t) q4a_attn_ta * ld * 4), spoil(picks.p, (size_t) T * top * 4), spoil(n_sel.p, T * 4u);
        q4g_qsa_select_pf(nullptr, a, pools_max, nullptr, 0);
        const std::vector<float>   s = get(score.p, (size_t) q4a_attn_ta * ld);
        const std::vector<int32_t> p = get(picks.p, (size_t) T * top), n = get(n_sel.p, (size_t) T);
        const size_t               rb = q8 ? 136 : 256;
        size_t                     bad = 0, bad_p = 0, all = 0;
        for (const int t : {0, 1, 31, T - 2, T - 1}) {  // (a warp has an even token and the odd one after it)
            const int          nv = q4a_pools_visible(st.n_pools, n0 + t, kp);
            const int          n_top = q4a_qsa_n_top(st.n_pools, top * kp, kp);
            const int          last  = (T - 1) / q4a_attn_ta * q4a_attn_ta;  // the scores left are the last batch's
            const float *      got   = s.data() + (size_t) std::max(t - last, 0) * (size_t) ld;
            std::vector<float> v((size_t) nv);
            for (int k = 0; k < nv; ++k) {
                const uint8_t * const row = kv.p + (size_t) order[(size_t) (k * kp / pc)] * page + 2 * plane +
                                            (size_t) (k % (pc / kp)) * rb;
                float key[idim];
                for (int i = 0; i < idim; ++i) {
                    const uint16_t * const h = reinterpret_cast<const uint16_t *>(q8 ? row + i / 32 * 34 : row);
                    key[i] = q8 ? (float) (int8_t) row[i / 32 * 34 + 2 + i % 32] * widened(h[0]) : widened(h[i]);
                }
                float sum = 0.0f;
                for (int j = 0; j < ih; ++j) {
                    const float * const x = hiq.data() + ((size_t) t * ih + j) * idim;
                    float               d[32], e[32];
                    for (int l = 0; l < 32; ++l) {
                        d[l] = 0.0f;
                        for (int i = l; i < idim; i += 32) {
                            d[l] = std::fma(x[i], key[i], d[l]);
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        for (int l = 0; l < 32; ++l) {
                            e[l] = d[l] + d[l ^ off];
                        }
                        std::memcpy(d, e, sizeof(d));
                    }
                    sum = sum + std::fmax(d[0], 0.0f) * a.wgt;
                }
                v[(size_t) k] = sum + 0.0f;
                if (t >= last && nv > n_top) {
                    ++all;
                    bad += std::memcmp(&v[(size_t) k], &got[k], 4) != 0;
                }
            }
            for (int k = nv; t >= last && nv > n_top && k % 32 != 0; ++k) {  // pools it does not see yet
                ++all;
                bad += !(got[k] == -INFINITY);
            }
            std::vector<int32_t> w((size_t) nv);
            std::iota(w.begin(), w.end(), 0);
            if (nv > n_top) {
                std::stable_sort(w.begin(), w.end(),
                                 [&](int32_t x, int32_t y) { return v[(size_t) x] > v[(size_t) y]; });
                w.resize((size_t) n_top);
                std::sort(w.begin(), w.end());
            }
            bad_p += n[(size_t) t] != (int32_t) w.size() ||
                     !std::equal(w.begin(), w.end(), p.begin() + (size_t) t * top);
        }
        differ(q8 ? "a prompt's scores, Q8_0" : "a prompt's scores, FP16", n0, T, where, bad, all);
        differ(q8 ? "a prompt's picks, Q8_0" : "a prompt's picks, FP16", n0, T, where, bad_p, 5);
        const double x = ms([&] { q4g_qsa_select_pf(nullptr, a, pools_max, nullptr, 0); });
        std::printf("%6d tokens, pages %-11s: the picks of a prompt step of %d (%s) %6.3f ms\n", n0 + T, where, T,
                    q8 ? "Q8_0" : "FP16", x);
    }
};

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::fprintf(stderr, "no CUDA device\n");
        return 77;
    }
    try {
        card            c;
        memory<uint8_t> own((size_t) 16 * page);  // the first blocks of cells on the card, at the pages' places there
        for (int i = 0; i < 16; ++i) {
            Q4G_CHECK(cudaMemcpy(own.p + (size_t) i * page, c.kv.p + (size_t) c.order[(size_t) i] * page, page,
                                 cudaMemcpyHostToDevice));
        }
        const std::vector<int32_t> plain = [] {
            std::vector<int32_t> v((size_t) pages);
            std::iota(v.begin(), v.end(), 0);
            return v;
        }();
        for (const int T : {1, 3, 8, 40}) {
            for (const int n0 : {0, 253, 2045, 2500, 8000, 64001, 120000, cells_max - T}) {
                if (T == 1 || n0 != 64001) {
                    c.scores(n0, T, c.kv.p, "in host RAM");
                    if (T <= 8) {
                        c.attention(n0, T, c.kv.p, "in host RAM");
                    }
                }
            }
        }
        if (q4g_p4_compiled() && q4g_p4_cur_dev()) {
            for (const int n0 : {1000, 2048, 2500, 32000, 120000, cells_max - 64}) {
                c.prompt(n0, 64, c.kv.p, "in host RAM", false);
            }
            c.prompt(2500, 40, c.kv.p, "in host RAM", false);
            c.prompt(5003, 64, c.kv.p, "in host RAM", true);
        }
        put(c.tab.p, plain);
        for (const int n0 : {0, 253, 2500, 4000}) {
            for (const int T : {1, 8}) {
                c.scores(n0, T, own.p, "on the card");
                c.attention(n0, T, own.p, "on the card");
            }
        }
        std::printf(c.ok ? "the same bits everywhere\n" : "FAILED\n");
        return c.ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
