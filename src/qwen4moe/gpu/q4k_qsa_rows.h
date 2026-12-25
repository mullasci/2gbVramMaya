// Project Maya - qwen4moe
//
// gpu/q4k_qsa_rows.h - the indexer's scores over FP16 pooled keys that are loaded 16 bytes at a time:
//   q4k_qsa_score_rows<NT>   grid (ceil(kpool_pad(max_pools) / 64), ceil(Ta / 8)), NT = 256: the result of
//                            q4k_qsa_score (gpu/q4k_qsa.h) for 64 pools and up to 8 tokens
//
// Why: q4k_qsa_score reads a key again for every head and token, two bytes at a time. With the KV pages in host memory
// each of those loads is a trip over the bus. Behind 120,000 tokens that takes a GTX 1050 23 ms for each layer and
// token, and this kernel 0.7 ms, which is what the bus needs for the keys alone.
//
// Same bits: in the canonical dot product of 128 values (q4k_kv_dot, GPU_DESIGN.md 5.3) lane l of 16 has the values
// 8 l .. 8 l + 7, one chain in increasing order. These are the 16 bytes that it loads here, once for all heads and
// tokens. tests/qwen4moe/gpu/test_qsa.cpp (qsa_rows) holds it to q4k_qsa_score.

#pragma once

#include "q4k_gemvf.h"  // q4f_w4, q4f_ld16
#include "q4k_qsa.h"

#include <cstdint>

constexpr int q4y_nt     = 256;
constexpr int q4y_each   = 4;                       // pools of a group of 16 lanes
constexpr int q4y_pools  = q4y_nt / 16 * q4y_each;  // of a work-group
constexpr int q4y_tokens = 8;

// the queries of a work-group's tokens
Q4_HD size_t q4k_qsa_rows_lds(int32_t tokens, int32_t ih) {
    return (size_t) tokens * (size_t) ih * 128u * sizeof(float);
}

template <int NT> Q4_DEV void q4k_qsa_score_rows(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == q4y_nt, "q4k_qsa_score_rows: NT is 256 (16 groups of 16 lanes)");
    const q4_step & st  = *a.seq.step;
    const int       t0  = a.t0 + it.by() * q4y_tokens;
    const int       n   = q4_min(st.T - t0, q4y_tokens);
    const int       pad = q4a_kpool_pad(st.n_pools), pb = it.bx() * q4y_pools;
    if (n <= 0 || pb >= pad) {
        return;
    }
    // [token][head][8 values][16 lanes]: the lanes read neighbouring places
    float * const qs = reinterpret_cast<float *>(lds);
    for (int i = it.tid(); i < n * a.ih * 128; i += NT) {
        qs[(i & ~127) + (i & 7) * 16 + ((i & 127) >> 3)] = a.iq[(int64_t) t0 * a.ih * 128 + i];
    }
    const int lane = q4_lane16(it), most = q4a_pools_visible(st.n_pools, st.n0 + t0 + n - 1, a.kp);
    q4f_w4    w[q4y_each];
    Q4_UNROLL
    for (int j = 0; j < q4y_each; ++j) {  // (neighbouring groups have neighbouring pools)
        const int p = pb + 16 * j + q4_group16(it);
        w[j]        = q4f_w4{{0u, 0u, 0u, 0u}};
        if (p < most) {
            w[j] = q4f_ld16(q4a_pool_key(a.kv, st.slot, p, a.kp, 128) + 16 * lane);
        }
    }
    q4_sync(it);
    for (int t = 0; t < n; ++t) {
        const int     nv  = q4a_pools_visible(st.n_pools, st.n0 + t0 + t, a.kp);
        float * const row = a.score + (int64_t) (t0 - a.t0 + t) * a.ld_score;
        Q4_UNROLL
        for (int j = 0; j < q4y_each; ++j) {
            const int p = pb + 16 * j + q4_group16(it);
            float     s = 0.0f;
            for (int h = 0; h < a.ih; ++h) {
                const float * const q   = qs + (t * a.ih + h) * 128 + lane;
                float               acc = 0.0f;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    acc = q4x_fma(q[16 * i], q4_f16_to_f32((uint16_t) (w[j].v[i >> 1] >> (16 * (i & 1)))), acc);
                }
                s = s + q4_max(q4_sum16(it, acc), 0.0f) * a.wgt;
            }
            if (lane == 0 && p < pad) {
                row[p] = p < nv ? s + 0.0f : q4k_ninf();
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher (gpu/q4g_qsa.cu: CUDA, HIP and the emulation), with q4g_qsa_select's arguments: these scores, its top-k

#if !defined(Q4_GPU_SYCL)
inline bool q4g_qsa_rows_supported(const q4a_qsa_sel & a) {
    return a.kv.kv_type == q4a_kv_f16 && a.idim == 128 && a.ih > 0 &&
           q4k_qsa_rows_lds(q4y_tokens, a.ih) <= (size_t) Q4_LDS_MAX &&
           (((uint64_t) (uintptr_t) a.kv.pages | a.kv.page_bytes | a.kv.kp_off) & 15u) == 0u;
}
void q4g_qsa_select_rows(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools);
#endif
