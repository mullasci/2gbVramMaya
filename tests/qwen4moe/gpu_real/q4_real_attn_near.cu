// Project Maya - qwen4moe
//
// The attention of a prompt step over KV pages in host memory, on the card: read where they lie (q4g_p4_attn_pf) and a
// block of pages at a time through a copy on the card (q4g_p4_attn_part, as q4_dev_forward.cpp attn_near queues it).
// The bits have to be the same, whatever the size of a block: up to 2,048 tokens of context, where every token attends
// to all of it, and beyond, where a token has its picked cells. So do those of q4g_p4_attn_pf with the pages on the
// card, which then takes the kernel of the blocks. All are also held to the attention written out here for the host. It
// prints the time of both, which is what the copy is for.
#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4g_p4.h"

#include "q4_gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

constexpr int nkv = 2, nh = 16, hd = 256, kp = 4, pc = 256, top = 512;  // Qwen4's: heads, a pool's cells, pools picked
constexpr int cells_max = 12288, T_max = 64, pages = cells_max / pc;
constexpr size_t plane = (size_t) pc * nkv * hd * 2;  // a page's K rows, or its V rows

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

uint32_t rnd() {
    static uint64_t s = 88172645463325252ull;
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return (uint32_t) (s >> 32);
}
float small() { return (float) ((int) (rnd() % 2001) - 1000) / 1000.0f; }

struct card {
    memory<uint8_t> kv{pages * 2 * plane, true}, rec{sizeof(q4_step)};
    memory<int32_t> tab{pages}, near_tab{pages}, picks{(size_t) T_max * top}, n_sel{T_max};
    memory<float>   q{(size_t) T_max * nh * hd}, gate{(size_t) T_max * nh * hd}, out{(size_t) T_max * nh * hd};
    memory<float>   carry{(size_t) T_max * nh * 2};
    std::vector<int32_t> page;  // of a sequence's block of cells: any order
    std::vector<int32_t> hp, hn;  // what the step's tokens picked, as the host sees it
    std::vector<float>   hq, hg;  // the queries and gates

    card() {
        uint16_t * const h = reinterpret_cast<uint16_t *>(kv.p);
        for (size_t i = 0; i < pages * plane; ++i) {  // FP16 of up to +-1, of any size
            h[i] = (uint16_t) ((rnd() & 0x83ffu) | ((8 + rnd() % 7) << 10));
        }
        for (int i = 0; i < pages; ++i) {
            page.push_back((i * 7 + 3) % pages);
        }
        put(tab.p, page);
        std::vector<float> v((size_t) T_max * nh * hd);
        for (memory<float> * m : {&q, &gate}) {
            for (float & x : v) {
                x = small() * (m == &q ? 4.0f : 1.0f);
            }
            put(m->p, v);
            (m == &q ? hq : hg) = v;
        }
    }

    // the attention of a step's token t, in double precision
    std::vector<double> host(int n0, int t) const {
        static const std::vector<double> value = [] {  // of an FP16
            std::vector<double> f(65536);
            for (int i = 0; i < 65536; ++i) {
                const int e = i >> 10 & 31, m = i & 1023;
                f[(size_t) i] = std::ldexp(e == 0 ? m : 1024 + m, e == 0 ? -24 : e - 25) * (i >= 32768 ? -1.0 : 1.0);
            }
            return f;
        }();
        std::vector<int> cell;
        const int        rank = n0 + t, n = hn[(size_t) t];
        for (int i = 0; i < n * kp; ++i) {
            cell.push_back(hp[(size_t) (t * top + i / kp)] * kp + i % kp);
        }
        for (int c = rank + 1 - (rank + 1) % kp; c <= rank; ++c) {
            cell.push_back(c);
        }
        std::vector<double> out((size_t) nh * hd), s(cell.size());
        for (int h = 0; h < nh; ++h) {
            const auto row = [&](int c, size_t off) {
                return reinterpret_cast<const uint16_t *>(kv.p + (size_t) page[(size_t) (c / pc)] * 2 * plane + off) +
                       (size_t) (c % pc * nkv + h / 8) * hd;
            };
            double most = -1e300, sum = 0.0;
            for (size_t i = 0; i < cell.size(); ++i) {
                const uint16_t * const k = row(cell[i], 0);
                s[i]                     = 0.0;
                for (int d = 0; d < hd; ++d) {
                    s[i] += (double) hq[(size_t) ((t * nh + h) * hd + d)] / 16.0 * value[k[d]];
                }
                most = std::max(most, s[i]);
            }
            for (size_t i = 0; i < cell.size(); ++i) {
                const double           p = std::exp(s[i] - most);
                const uint16_t * const v = row(cell[i], plane);
                sum += p;
                for (int d = 0; d < hd; ++d) {
                    out[(size_t) (h * hd + d)] += p * value[v[d]];
                }
            }
            for (int d = 0; d < hd; ++d) {
                out[(size_t) (h * hd + d)] /= sum * (1.0 + std::exp(-(double) hg[(size_t) ((t * nh + h) * hd + d)]));
            }
        }
        return out;
    }
    // A step of T tokens behind n0 cells. With a context of more than 4 top cells each token picks its pools: any, or
    // for every other token those of every fifth page before any, so that some lie far apart.
    q4a_attn step(int n0, int T) {
        q4_step st{};
        st.T = T, st.n0 = n0, st.slot = 0;
        Q4G_CHECK(cudaMemcpy(rec.p, &st, sizeof(st), cudaMemcpyHostToDevice));
        std::vector<int32_t> l((size_t) T_max * top), n((size_t) T_max);
        for (int t = 0; t < T; ++t) {
            const int all = (n0 + t + 1) / kp;
            n[(size_t) t] = std::min(all, top);
            std::vector<int32_t> p((size_t) all);
            for (int i = 0; i < all; ++i) {
                p[(size_t) i] = i;
            }
            for (int i = 0; all > top && i < all; ++i) {
                std::swap(p[(size_t) i], p[(size_t) (i + (int) (rnd() % (uint32_t) (all - i)))]);
            }
            if (all > top && t % 2 == 1) {
                std::stable_partition(p.begin(), p.end(), [](int32_t x) { return x * kp / pc % 5 == 0; });
            }
            std::sort(p.begin(), p.begin() + n[(size_t) t]);
            std::copy(p.begin(), p.begin() + n[(size_t) t], l.begin() + (size_t) t * top);
        }
        put(picks.p, l), put(n_sel.p, n);
        hp = l, hn = n;
        q4a_attn a{};
        a.seq.step = reinterpret_cast<const q4_step *>(rec.p), a.seq.rec = rec.p, a.seq.T_cap = T;
        a.kv.pages = kv.p, a.kv.page_bytes = 2 * plane, a.kv.page_cells = pc, a.kv.page_tab = tab.p;
        a.kv.max_pages = pages, a.kv.k_off = 0, a.kv.v_off = plane, a.kv.kv_type = q4a_kv_f16;
        a.kv.nkv = nkv, a.kv.hd = hd, a.kv.n_ctx = cells_max;
        a.q = q.p, a.gate = gate.p, a.nh = nh, a.scale = 1.0f / 16.0f, a.kp = kp;
        a.pools = picks.p, a.ld_pools = top, a.n_sel = n_sel.p, a.out = out.p;
        return a;
    }
    void whole(const q4a_attn & a) {
        if (!q4g_p4_attn_pf(nullptr, a)) {
            throw q4::error("no such kernel on this device");
        }
    }
    void blocks(int n) {  // of n pages, for parts(): the last page of the block before stays
        std::vector<int32_t> v(pages);
        for (int i = 0; i < pages; ++i) {
            v[(size_t) i] = i % (n + 1);
        }
        put(near_tab.p, v);
    }
    void parts(q4a_attn a, uint8_t * room, int n, int cells) {
        const q4a_kv far = a.kv;
        a.kv.pages = room, a.kv.page_tab = near_tab.p;
        for (int p0 = 0; p0 * pc < cells; p0 += n) {
            for (int i = p0; i < p0 + n && i * pc < cells; ++i) {
                Q4G_CHECK(cudaMemcpyAsync(room + (size_t) (i % (n + 1)) * 2 * plane,
                                          far.pages + (size_t) page[(size_t) i] * 2 * plane, 2 * plane,
                                          cudaMemcpyHostToDevice, nullptr));
            }
            (void) q4g_p4_attn_part(nullptr, a, far, p0 * pc, (p0 + n) * pc, carry.p);
        }
    }
    std::vector<float> result(int T) {
        std::vector<float> v((size_t) T * nh * hd);
        Q4G_CHECK(cudaMemcpy(v.data(), out.p, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Q4G_CHECK(cudaMemset(out.p, 0x5a, v.size() * sizeof(float)));
        return v;
    }
};

template <class F> double ms(const F & f) {
    double best = 1e30;
    for (int i = 0; i < 3; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        Q4G_CHECK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::fprintf(stderr, "no CUDA device\n");
        return 77;
    }
    if (!q4g_p4_compiled() || !q4g_p4_cur_dev()) {
        std::fprintf(stderr, "not a Pascal card, or a build without its kernels\n");
        return 77;
    }
    try {
        card            c;
        memory<uint8_t> room((size_t) 9 * 2 * plane), own((size_t) pages * 2 * plane);
        bool            ok = true;
        Q4G_CHECK(cudaMemcpy(own.p, c.kv.p, (size_t) pages * 2 * plane, cudaMemcpyHostToDevice));
        for (const int T : {9, 32, 64}) {
            for (const int n0 : {0, 7, 230, 256, 1000, 2048 - T, 2045, 2500, 4090, 7000, cells_max - T}) {
                const int      cells = n0 + T;
                const q4a_attn a     = c.step(n0, T);
                c.whole(a);
                const std::vector<float> want = c.result(T);
                for (const int t : {0, T - 1}) {
                    const std::vector<double> h = c.host(n0, t);
                    double                    most = 0.0, off = 0.0;
                    for (size_t i = 0; i < h.size(); ++i) {
                        most = std::max(most, std::fabs(h[i]));
                        off  = std::max(off, std::fabs(h[i] - (double) want[(size_t) t * h.size() + i]));
                    }
                    if (!(off <= 1e-4 * most)) {
                        std::fprintf(stderr, "T %d, %d cells, token %d: off the host's by up to %g; the largest: %g\n",
                                     T, cells, t, off, most);
                        ok = false;
                    }
                }
                for (const int block : {0, 1, 4, 8}) {  // 0: the pages on the card
                    if (block == 0) {
                        q4a_attn b = a;
                        b.kv.pages = own.p;
                        c.whole(b);
                    } else {
                        c.blocks(block);
                        c.parts(a, room.p, block, cells);
                    }
                    const std::vector<float> got = c.result(T);
                    double                   off = 0.0;
                    size_t                   bits = 0;
                    for (size_t i = 0; i < want.size(); ++i) {
                        bits += std::memcmp(&want[i], &got[i], 4) != 0;
                        off = std::max(off, (double) std::fabs(want[i] - got[i]));
                    }
                    if (bits != 0) {
                        std::fprintf(stderr, "T %d, %d cells, blocks of %d pages (0: all of them on the card): %zu of "
                                             "%zu values differ, by up to %g\n",
                                     T, cells, block, bits, want.size(), off);
                        ok = false;
                    }
                }
                if (T != 9 && n0 >= 1000 && n0 != 2045) {
                    c.blocks(4);
                    const double w = ms([&] { c.whole(a); }), p = ms([&] { c.parts(a, room.p, 4, cells); });
                    std::printf("T %2d, %5d cells: %6.1f ms read where they lie, %6.1f ms by blocks of 4 pages\n", T,
                                cells, w, p);
                }
            }
        }
        std::printf(ok ? "the same bits, whatever the size of a block\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
