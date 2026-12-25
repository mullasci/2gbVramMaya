// Project Maya - qwen4moe
//
// gpu/q4k_attn_rows.h - the attention of 1 to 8 tokens over FP16 KV rows that are loaded 16 bytes at a time:
//   q4k_attn_rows<NT>   grid (slots, nkv, T), NT = 256: the partial results of q4k_attn_fast<256, 8, FP16>
//                       (gpu/q4k_attn_fast.h) for a layer with an indexer (kp > 0). q4k_attn_fast_merge adds them up
//
// Why: q4k_attn_fast loads the rows two bytes at a time, the V rows one after the other. With the KV pages in host
// memory a token of a GTX 1050 waits 0.94 ms for each layer once it has 2,048 cells to read, and with this kernel
// 0.43 ms. The bus alone takes 0.37 ms for them. On pages in the card's own memory it is the faster one as well.
//
// How: 32 threads load a row at once, 16 bytes each. All rows of a chunk are asked for together, so that a work-group
// waits once for a chunk and not for every row. The K rows go through group-local memory, because a lane needs 16
// values of one row, and then the V rows take their place there, because a thread needs one value of every row.
//
// Same bits: the chunks, their order in a slot, the order of the products and of the sums are q4k_attn_fast's.
// tests/qwen4moe/gpu/test_attn.cpp (attn_rows) holds it to that.

#pragma once

#include "q4k_attn_fast.h"

#include <cstdint>

constexpr int q4v_nt    = 256;
constexpr int q4v_cells = q4k_attn_fast_chunk;  // of a chunk
constexpr int q4v_each  = q4v_cells / 8;        // rows of a run of 32 threads

// a chunk's rows, the queries of the 8 heads, the weights by cell and by head, six values for each head
Q4_HD size_t q4k_attn_rows_lds() {
    return (size_t) q4v_cells * 512u + 8u * 256u * sizeof(float) + 2u * q4v_cells * 8u * sizeof(float) +
           6u * 8u * sizeof(float);
}

Q4_DEV float q4v_exp(float x) {  // q4k_attn_fast's
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
    return __expf(x);
#else
    return q4x_expf(x);
#endif
}

template <int NT> Q4_DEV void q4k_attn_rows(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == q4v_nt && q4v_cells % 16 == 0, "q4k_attn_rows: NT is 256");
    const q4_step & st = *a.seq.step;
    const int       t  = it.bz();
    if (t >= st.T) {
        return;
    }
    const int rank   = st.n0 + t, kp = a.kp;
    const int n_kept = q4k_attn_kept(a, t, rank), n_tail = (rank + 1) % kp, n_pool = n_kept - n_tail;
    const int slots  = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    const int ns     = q4k_attn_fast_ns(n_kept, slots), s = it.bx(), g = it.by();
    if (s >= ns) {
        return;
    }
    const int       tid = it.tid(), g16 = q4_group16(it), l16 = q4_lane16(it), run = tid >> 5, at = tid & 31;
    const int       n_chunks = (n_kept + q4v_cells - 1) / q4v_cells;
    const int32_t * pools    = a.pools + (int64_t) t * a.ld_pools;
    const float     ninf     = q4k_ninf();

    unsigned char * p  = lds;
    q4f_w4 * const  rs = q4_lds_take<q4f_w4>(p, (size_t) q4v_cells * 32u);  // [cell][32]
    float * const   qs = q4_lds_take<float>(p, 8u * 256u);                  // [head][4][16 lanes][4]
    float * const   xs = q4_lds_take<float>(p, 8u * (size_t) q4v_cells);    // [head][cell]: the scores, the weights
    float * const   ws = q4_lds_take<float>(p, 8u * (size_t) q4v_cells);    // [cell][head]: the weights
    float * const   hv = q4_lds_take<float>(p, 6u * 8u);
    float *         ms = hv, *ls = hv + 8, *mc = hv + 16, *fa = hv + 32, *fb = hv + 40;

    const float * const q = a.q + ((int64_t) t * a.nh + (int64_t) g * 8) * 256;
    float               o[8];
    Q4_UNROLL
    for (int h = 0; h < 8; ++h) {
        qs[h * 256 + ((tid & 15) >> 2) * 64 + (tid >> 4) * 4 + (tid & 3)] = q[h * 256 + tid];
        o[h]                                                             = 0.0f;
    }
    if (tid < 8) {
        ms[tid] = ninf;
        ls[tid] = 0.0f;
    }
    bool have = false;
    for (int c = s; c < n_chunks; c += ns) {
        const int e0 = c * q4v_cells;
        const int nc = n_kept - e0 < q4v_cells ? n_kept - e0 : q4v_cells;
        // the rows this thread loads from; past the end the chunk's first, which get no weight
        const uint8_t *kr[q4v_each], *vr[q4v_each];
        Q4_UNROLL
        for (int i = 0; i < q4v_each; ++i) {
            const int j    = 8 * i + run, e = j < nc ? e0 + j : e0;
            const int cell = e < n_pool ? pools[e / kp] * kp + e % kp : rank + 1 - n_tail + (e - n_pool);
            kr[i]          = q4a_k_row(a.kv, st.slot, cell, g) + 16 * at;
            vr[i]          = q4a_v_row(a.kv, st.slot, cell, g) + 16 * at;
        }
        q4f_w4 k[q4v_each], v[q4v_each];
        Q4_UNROLL
        for (int i = 0; i < q4v_each; ++i) {
            k[i] = q4f_ld16(kr[i]);
        }
        Q4_UNROLL
        for (int i = 0; i < q4v_each; ++i) {
            v[i] = q4f_ld16(vr[i]);
        }
        q4_sync(it);  // (the last chunk's rows are read)
        Q4_UNROLL
        for (int i = 0; i < q4v_each; ++i) {
            q4f_st16(rs + (8 * i + run) * 32 + at, k[i]);
        }
        q4_sync(it);

        // the scores: a group of 16 lanes has a cell, a lane 16 values of it
        Q4_UNROLL
        for (int r = 0; r < q4v_cells / 16; ++r) {
            const int    j  = 16 * r + g16;
            const q4f_w4 k0 = q4f_ld16(rs + j * 32 + 2 * l16), k1 = q4f_ld16(rs + j * 32 + 2 * l16 + 1);
            float        kv[16];
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                const uint32_t u = i < 8 ? k0.v[i >> 1] : k1.v[(i - 8) >> 1];
                kv[i]            = q4_f16_to_f32((uint16_t) (u >> (16 * (i & 1))));
            }
            Q4_UNROLL
            for (int h = 0; h < 8; ++h) {
                float acc = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const q4f_w4 x = q4f_ld16(qs + h * 256 + m * 64 + l16 * 4);
                    acc            = q4_fma(q4_as_f32(x.v[0]), kv[4 * m],
                                            q4_fma(q4_as_f32(x.v[1]), kv[4 * m + 1],
                                                   q4_fma(q4_as_f32(x.v[2]), kv[4 * m + 2],
                                                          q4_fma(q4_as_f32(x.v[3]), kv[4 * m + 3], acc))));
                }
                const float d = q4_sum16(it, acc);
                if (l16 == 0) {
                    xs[h * q4v_cells + j] = j < nc ? d * a.scale : ninf;
                }
            }
        }
        q4_sync(it);
        Q4_UNROLL
        for (int i = 0; i < q4v_each; ++i) {
            q4f_st16(rs + (8 * i + run) * 32 + at, v[i]);
        }
        {
            const int h = g16;
            float     m = ninf;
            if (h < 8) {
                Q4_UNROLL
                for (int j = l16; j < q4v_cells; j += 16) {
                    m = q4_max(m, xs[h * q4v_cells + j]);
                }
            }
            m = q4_max16(it, m);
            if (h < 8 && l16 == 0) {
                mc[h] = m;
            }
        }
        q4_sync(it);
        if (tid < 8 * q4v_cells) {  // (at most 256)
            const int   h = tid / q4v_cells, j = tid % q4v_cells;
            const float x = j < nc ? q4v_exp(xs[tid] - mc[h]) : 0.0f;
            xs[tid]       = x;
            ws[j * 8 + h] = x;
        }
        q4_sync(it);
        {
            const int   h  = g16;
            const float lc = q4_vsum16(it, xs + (h < 8 ? h : 0) * q4v_cells, h < 8 ? nc : 0);
            if (h < 8 && l16 == 0) {
                if (!have) {
                    ms[h] = mc[h];
                    ls[h] = lc;
                } else {
                    const float m2 = q4_max(ms[h], mc[h]);
                    fa[h]          = q4v_exp(ms[h] - m2);
                    fb[h]          = q4v_exp(mc[h] - m2);
                    ls[h]          = q4x_fma(lc, fb[h], ls[h] * fa[h]);
                    ms[h]          = m2;
                }
            }
        }
        q4_sync(it);

        // the weighted sum: a thread has one value of every row, and all heads
        const uint16_t * const vs = reinterpret_cast<const uint16_t *>(rs) + tid;
        float                  pv[8];
        Q4_UNROLL
        for (int h = 0; h < 8; ++h) {
            pv[h] = 0.0f;
        }
        for (int j = 0; j < nc; ++j) {
            const float  x  = q4_f16_to_f32(vs[256 * j]);
            const q4f_w4 w0 = q4f_ld16(ws + 8 * j), w1 = q4f_ld16(ws + 8 * j + 4);
            Q4_UNROLL
            for (int h = 0; h < 4; ++h) {
                pv[h]     = q4_fma(q4_as_f32(w0.v[h]), x, pv[h]);
                pv[4 + h] = q4_fma(q4_as_f32(w1.v[h]), x, pv[4 + h]);
            }
        }
        Q4_UNROLL
        for (int h = 0; h < 8; ++h) {
            o[h] = have ? q4_fma(pv[h], fb[h], o[h] * fa[h]) : pv[h];
        }
        have = true;
    }
    q4_sync(it);

    const int64_t b0 = ((int64_t) t * a.nh + (int64_t) g * 8) * slots;
    Q4_UNROLL
    for (int h = 0; h < 8; ++h) {
        a.part[(b0 + h * slots + s) * (256 + 2) + tid] = o[h];
    }
    if (tid < 8) {
        float * const to = a.part + (b0 + tid * slots + s) * (256 + 2);
        to[256]          = ms[tid];
        to[257]          = ls[tid];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher (gpu/q4g_attn_fast.cu: CUDA, HIP and the emulation), with q4g_attn_fast's argument, and then its merge

#if !defined(Q4_GPU_SYCL)
inline bool q4g_attn_rows_supported(const q4a_attn & a) {
    return q4g_attn_fast_supported(a) && a.kv.kv_type == q4a_kv_f16 && a.kp > 0 && a.nh == 8 * a.kv.nkv &&
           !a.kv.k_q4 && !a.kv.v_q4 &&
           (((uint64_t) (uintptr_t) a.kv.pages | a.kv.page_bytes | a.kv.k_off | a.kv.v_off) & 15u) == 0u;
}
void q4g_attn_rows(q4g_stream_t s, const q4a_attn & a);
#endif
