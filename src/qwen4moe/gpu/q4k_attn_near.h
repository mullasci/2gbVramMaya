// Project Maya - qwen4moe
//
// gpu/q4k_attn_near.h - the attention of a prompt step on Pascal over FP16 KV rows in the card's memory, all at once or
// a block of pages at a time (docs/qwen4moe/GPU_DESIGN.md 4.8.7). The bits are those of q4k_attn_p4_pf.
//
//   q4k_attn_near<NT>   grid (T, nkv): the cells [c_from, c_until) of one token, for the 8 heads that share a KV head
//
// Why: q4k_attn_p4_pf reads a tile of 16 cells for four tokens, which is right where a load is a trip over the bus. In
// a context longer than top_k every token has picked its own cells, and a tile is read for one. Its 256 threads then
// have a head for each warp, so a value loaded from shared memory serves one product, and only two work-groups fit a
// core. Here a warp has four heads and the rows stay FP16 in shared memory, which makes room for seven work-groups.
//   - The conversion is part of the product: the bits of an FP16, moved into place, are an FP32 that is 2^112 times
//     smaller, and the queries and weights are 2^112 times larger. The products are exact in between, so the sums have
//     the same bits.
//   - 32 sums over a warp take 31 exchanges instead of 160: in each a lane hands half of its values to another lane and
//     adds what it gets (q4n_deal), so that every lane has one of the sums in the end.
//
// Parts: both ends are whole pages, and one part follows the other from cell 0 on. In between the running sums wait in
// a.out, and the largest score and the sum of the weights in carry [T][nh][2]. The tiles are those of the attention in
// one go: one that reaches into the next part is left to that. Its first cells then come from the page before the part,
// which a.kv still has to have, or if they lie further back from `far`, which has every page. With all pages in the
// card's memory a single part does it (q4g_p4_attn_pf), and carry is not used.
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"

#include <cstddef>
#include <cstdint>

constexpr int q4n_nt = 64;  // two warps of four heads each
constexpr int q4n_bk = 16;  // the cells of a tile (q4k_attn_p4_bk)

// a tile's rows, its weights [cell][head], a factor for each head and the addresses of the K and V rows
Q4_HD size_t q4k_attn_near_lds() {
    return q4n_bk * (256u * sizeof(uint16_t) + 8u * sizeof(float) + 2u * sizeof(void *)) + 8u * sizeof(float);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && \
    __CUDA_ARCH__ < 700

// Of 2 HALF values a lane keeps the half its bit HALF names and sends the other. After HALF = 16, 8, 4, 2, 1 lane l has
// in x[0] the sum of x[l] over the warp, added in the order of five exchanges of a single value.
template <int HALF> Q4_DEV void q4n_deal(const q4_item & it, float (&x)[32]) {
    const bool hi = (it.tid() & HALF) != 0;
    Q4_UNROLL
    for (int i = 0; i < HALF; ++i) {
        x[i] = (hi ? x[HALF + i] : x[i]) + q4_shfl_xor(it, hi ? x[i] : x[HALF + i], HALF);
    }
}

// An FP16 (sign-extended) as the FP32 that is 2^112 times smaller; subnormals too.
Q4_DEV float q4n_small(int32_t v) { return q4_as_f32((uint32_t) (v << 13) & 0x8fffe000u); }

#endif

template <int NT>
Q4_DEV void q4k_attn_near(const q4_item & it, unsigned char * lds, const q4a_attn & a, const q4a_kv & far, int c_from,
                          int c_until, float * carry) {
    static_assert(NT == q4n_nt, "q4k_attn_near: NT is 64 (two warps of four heads)");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && \
    __CUDA_ARCH__ < 700
    const q4_step & st   = *a.seq.step;
    const int       t    = it.bx(), g = it.by(), tid = it.tid(), wid = tid >> 5, lane = tid & 31;
    const int       rank = st.n0 + t, kp = a.kp;
    if (t >= st.T || c_from > rank) {
        return;  // (no such token, or it is done)
    }
    unsigned char *  p     = lds;
    uint4 * const    s_row = q4_lds_take<uint4>(p, q4n_bk * 32);
    float * const    s_w   = q4_lds_take<float>(p, q4n_bk * 8);
    float * const    s_f   = q4_lds_take<float>(p, 8);
    const uint8_t ** s_k   = q4_lds_take<const uint8_t *>(p, q4n_bk);
    const uint8_t ** s_v   = q4_lds_take<const uint8_t *>(p, q4n_bk);

    // q4k_attn_p4_pf adds the weights of a tile in pairs of pairs where the four tokens of its work-group keep their
    // whole contexts, else one after the other
    bool pairs = true;
    for (int i = t & ~3; i <= (t | 3) && i < st.T; ++i) {
        pairs = pairs && a.n_sel[i] >= (st.n0 + i + 1) / kp;
    }

    // the kept cells: the pools ascend, the tail lies behind them; those of this part
    const int       n_sel = a.n_sel[t], n_tail = (rank + 1) % kp, n_kept = n_sel * kp + n_tail;
    const int32_t * pools = a.pools + (int64_t) t * a.ld_pools;
    const auto      tiles = [&](int c) {  // how many lie before cell c, a page's first, in whole tiles
        int lo = 0, hi = n_sel;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (pools[mid] * kp < c) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo * kp / q4n_bk * q4n_bk;
    };
    const int e_from = tiles(c_from), e_end = c_until <= rank ? tiles(c_until) : n_kept;

    const auto find = [&](int e0) {  // the rows of the tile at e0; a cell past the end: the first one's, and no weight
        if (tid < q4n_bk) {
            const int    e    = e0 + tid < e_end ? e0 + tid : e0;
            const int    cell = e < n_sel * kp ? pools[e / kp] * kp + e % kp : rank + 1 - n_tail + (e - n_sel * kp);
            if (cell < c_from - a.kv.page_cells) {
                s_k[tid] = q4a_k_row(far, st.slot, cell, g);
                s_v[tid] = q4a_v_row(far, st.slot, cell, g);
            } else {
                s_k[tid] = q4a_k_row(a.kv, st.slot, cell, g);
                s_v[tid] = q4a_v_row(a.kv, st.slot, cell, g);
            }
        }
    };
    const auto load = [&](const uint8_t * const * rows) {  // a warp has every other row, a lane 16 bytes of each
        uint4 x[q4n_bk / 2];
        Q4_UNROLL
        for (int i = 0; i < q4n_bk / 2; ++i) {
            x[i] = reinterpret_cast<const uint4 *>(rows[2 * i + wid])[lane];
        }
        Q4_UNROLL
        for (int i = 0; i < q4n_bk / 2; ++i) {
            s_row[(2 * i + wid) * 32 + lane] = x[i];
        }
    };
    const int16_t * const s16 = reinterpret_cast<const int16_t *>(s_row);

    // a lane has the values lane + 32 k of its warp's four heads
    constexpr float large = 5.192296858534828e33f;  // 2^112
    const int       h0    = 4 * wid;
    const int64_t   head  = (int64_t) t * a.nh + (int64_t) g * 8 + h0;
    const float *   q0    = a.q + head * 256 + lane;
    float * const   o0    = a.out + head * 256 + lane;
    float           q[4][8], o[4][8];
    Q4_UNROLL
    for (int h = 0; h < 4; ++h) {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            q[h][k] = q0[h * 256 + k * 32] * a.scale * large;
            o[h][k] = c_from > 0 ? o0[h * 256 + k * 32] : 0.0f;
        }
    }
    // ... and in the end the scores of cells lane % 8 and lane % 8 + 8 for one of the heads, with whose sums it goes on
    const float   ninf = q4k_ninf();
    const int     mine = lane >> 3, j0 = lane & 7;
    float * const wait = carry + 2 * (head + mine);
    float         m = c_from > 0 ? wait[0] : ninf, l = c_from > 0 ? wait[1] : 0.0f;

    if (e_from < e_end) {
        find(e_from);
    }
    q4_sync(it);
    for (int e0 = e_from; e0 < e_end; e0 += q4n_bk) {
        const int nc = e_end - e0 < q4n_bk ? e_end - e0 : q4n_bk;
        load(s_k);
        q4_sync(it);
        float s[2];
        for (int half = 0; half < 2; ++half) {
            float x[32];  // [head][cell]
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const float v = q4n_small(s16[(8 * half + j) * 256 + k * 32 + lane]);
                    Q4_UNROLL
                    for (int h = 0; h < 4; ++h) {
                        d[h] = q4_fma(q[h][k], v, d[h]);
                    }
                }
                Q4_UNROLL
                for (int h = 0; h < 4; ++h) {
                    x[8 * h + j] = d[h];
                }
            }
            q4n_deal<16>(it, x), q4n_deal<8>(it, x), q4n_deal<4>(it, x), q4n_deal<2>(it, x), q4n_deal<1>(it, x);
            s[half] = 8 * half + j0 < nc ? x[0] : ninf;
        }

        // the softmax so far, held to the largest score so far
        float mx = s[0] > s[1] ? s[0] : s[1];
        Q4_UNROLL
        for (int off = 4; off >= 1; off >>= 1) {
            const float y = q4_shfl_xor(it, mx, off);
            mx            = y > mx ? y : mx;
        }
        const float   mn = mx > m ? mx : m, f = m > ninf ? __expf(m - mn) : 0.0f;
        const float   w0 = s[0] > ninf ? __expf(s[0] - mn) : 0.0f, w1 = s[1] > ninf ? __expf(s[1] - mn) : 0.0f;
        float * const w  = s_w + h0 + mine;
        w[8 * j0]        = w0;
        w[8 * (j0 + 8)]  = w1;
        if (j0 == 0) {
            s_f[h0 + mine] = f;
        }
        q4_warp_sync(it);
        float sum = 0.0f;
        if (pairs) {
            sum = w0 + w1;
            Q4_UNROLL
            for (int off = 4; off >= 1; off >>= 1) {
                sum += q4_shfl_xor(it, sum, off);
            }
            sum = q4_shfl(it, sum, lane & ~7);
        } else {
            Q4_UNROLL
            for (int j = 0; j < q4n_bk; ++j) {
                sum += w[8 * j];
            }
        }
        l = q4x_fma(l, f, sum);
        m = mn;
        q4_sync(it);

        load(s_v);
        q4_sync(it);
        if (e0 + q4n_bk < e_end) {
            find(e0 + q4n_bk);
        }
        Q4_UNROLL
        for (int h = 0; h < 4; ++h) {
            const float y = s_f[h0 + h];
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                o[h][k] *= y;
            }
        }
        for (int j = 0; j < nc; ++j) {
            const float4 z    = *reinterpret_cast<const float4 *>(s_w + 8 * j + h0);
            const float  y[4] = {z.x * large, z.y * large, z.z * large, z.w * large};
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const float v = q4n_small(s16[j * 256 + k * 32 + lane]);
                Q4_UNROLL
                for (int h = 0; h < 4; ++h) {
                    o[h][k] = q4_fma(y[h], v, o[h][k]);
                }
            }
        }
        q4_sync(it);
    }

    const bool done = c_until > rank;
    if (j0 == 0) {
        if (done) {
            s_f[h0 + mine] = 1.0f / l;
        } else {
            wait[0] = m;
            wait[1] = l;
        }
    }
    q4_warp_sync(it);
    Q4_UNROLL
    for (int h = 0; h < 4; ++h) {
        const float y = done ? s_f[h0 + h] : 1.0f;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int at = h * 256 + k * 32;
            if (done) {
                const float att = o[h][k] * y;
                if (a.pregate != nullptr) {
                    a.pregate[head * 256 + lane + at] = att;
                }
                o0[at] = att * q4x_sigmoid(a.gate[head * 256 + lane + at]);
            } else {
                o0[at] = o[h][k];
            }
        }
    }
#else
    (void) it, (void) lds, (void) a, (void) far, (void) c_from, (void) c_until, (void) carry;
#endif
}
