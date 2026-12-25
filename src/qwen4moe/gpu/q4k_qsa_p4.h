// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_qsa_p4.h - Pascal (sm_61..69) tiled FP32 QSA pool scorer for batched prompt reading
// (idim = 128, ih = 4, kv_type in {Q8_0, F16}).
//
// Geometry: NT = 256 (8 warps), BM = 32 tokens, BN = 32 pools.
//   - Early exits immediately when nv_max <= n_top (contexts <= 8K, where every visible pool is kept).
//   - For sparse contexts (> 8K), stages 32 pool keys into 16 KiB SMEM once across all 32 tokens x 4 heads
//     (128x fewer pool key reads than q4k_qsa_score_cu) and writes coalesced 32-float score strips. The keys are loaded
//     16 bytes at a time: with the KV pages in host memory every load is a trip over the bus.
//   - A warp scores two tokens at a time against all 32 pools and then adds the 32 sums together (q4n_deal): 31
//     exchanges instead of 160, in the same order, so the bits are those of 32 sums one after the other.
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"
#include "q4k_attn_near.h"  // q4n_deal
#include "q4k_qsa.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_qsa_p4_nt = 256;
constexpr int q4k_qsa_p4_bm = 32;
constexpr int q4k_qsa_p4_bn = 32;

Q4_HD size_t q4k_qsa_p4_lds() {
    // s_K[32 pools][32 lanes][4] float (16384 B) + s_raw[32 * 136] (4352 B for coalesced uint4 Q8_0 staging)
    return (size_t) q4k_qsa_p4_bn * 128u * sizeof(float) + (size_t) q4k_qsa_p4_bn * 136u;
}

template <int NT>
Q4_DEV void q4k_qsa_score_p4(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == 256, "q4k_qsa_score_p4: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const q4_step & st     = *a.seq.step;
    const int       y0     = it.by() * q4k_qsa_p4_bm;
    const int       t0     = a.t0 + y0;
    const int       t_last = q4_min(st.T, t0 + q4k_qsa_p4_bm) - 1;
    if (t0 >= st.T || t_last < t0) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * q4k_qsa_p4_bn;
    if (pbase >= pad) {
        return;
    }
    const int nv_max = q4a_pools_visible(st.n_pools, st.n0 + t_last, a.kp);
    const int n_top  = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    if (nv_max <= n_top || pbase >= nv_max) {
        return;
    }

    const int      tid  = it.tid();
    const int      wid  = tid >> 5;
    const int      lane = tid & 31;  // its 4 values of a key (lane + 32*k), and its pool of a score strip
    const uint32_t kt   = a.kv.kv_type;

    float * const   s_K   = reinterpret_cast<float *>(lds);  // value e of pool p at ((p * 32 + e % 32) * 4 + e / 32)
    uint8_t * const s_raw = lds + (size_t) q4k_qsa_p4_bn * 128u * sizeof(float);
    // 8 values of one pool from value e0 on, a multiple of 8
    const auto put = [&](int p_loc, int e0, const float (&v)[8]) {
        float * const to = s_K + (p_loc * 32 + (e0 & 31)) * 4 + (e0 >> 5);
        Q4_UNROLL for (int i = 0; i < 8; ++i) {
            to[4 * i] = v[i];
        }
    };

    // Stage 32 pool keys x 128 floats into SMEM: each of the 256 threads has twice 8 values. When the 32 pools are a
    // contiguous strip inside a KV page, their bytes are loaded as coalesced uint4 (uint2 for the last pools).
    const int  n_live         = (nv_max - pbase) < q4k_qsa_p4_bn ? (nv_max - pbase) : q4k_qsa_p4_bn;
    const int  pools_per_page = a.kv.page_cells / a.kp;
    const bool strip = pools_per_page >= q4k_qsa_p4_bn && (pools_per_page & (q4k_qsa_p4_bn - 1)) == 0;
    if (kt == q4a_kv_q8_0 && strip) {
        const uint8_t * const base = q4a_pool_key(a.kv, st.slot, pbase, a.kp, 128);
        if (n_live == q4k_qsa_p4_bn) {
            const uint4 * const src4 = reinterpret_cast<const uint4 *>(base);
            uint4 * const       dst4 = reinterpret_cast<uint4 *>(s_raw);
            dst4[tid]                = src4[tid];
            if (tid < 16) {
                dst4[256 + tid] = src4[256 + tid];
            }
        } else {
            const int           n_u2 = n_live * 17;
            const uint2 * const src2 = reinterpret_cast<const uint2 *>(base);
            uint2 * const       dst2 = reinterpret_cast<uint2 *>(s_raw);
            for (int i = tid; i < n_u2; i += NT) {
                dst2[i] = src2[i];
            }
        }
        q4_sync(it);
    }
    uint4 x[2];
    if (kt != q4a_kv_q8_0) {
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            const int j = tid + NT * i, p_loc = j >> 4;
            x[i]        = make_uint4(0u, 0u, 0u, 0u);
            if (p_loc < n_live) {
                x[i] = reinterpret_cast<const uint4 *>(q4a_pool_key(a.kv, st.slot, pbase + p_loc, a.kp, 128))[j & 15];
            }
        }
    }
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
        const int j = tid + NT * i, p_loc = j >> 4, e0 = (j & 15) << 3;
        float     v[8];
        if (kt == q4a_kv_q8_0) {
            const uint8_t * bp = nullptr;
            if (p_loc < n_live) {
                bp = strip ? s_raw + p_loc * 136 : q4a_pool_key(a.kv, st.slot, pbase + p_loc, a.kp, 128);
                bp += (e0 >> 5) * 34;
            }
            const float      sc  = bp != nullptr ? q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(bp)) : 0.0f;
            const uint16_t * qp2 = reinterpret_cast<const uint16_t *>(bp + 2 + (e0 & 31));
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const uint16_t v2 = bp != nullptr ? qp2[k] : (uint16_t) 0u;
                v[2 * k + 0]      = (float) (int8_t) (v2 & 0xffu) * sc;
                v[2 * k + 1]      = (float) (int8_t) (v2 >> 8) * sc;
            }
        } else {
            const uint32_t u[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                v[k] = q4_f16_to_f32((uint16_t) (u[k >> 1] >> (16 * (k & 1))));
            }
        }
        put(p_loc, e0, v);
    }
    q4_sync(it);

    const int p_out = pbase + lane;
    for (int ta = t0 + 2 * wid; ta <= t_last; ta += NT / 16) {  // two tokens a warp at a time
        const bool two = ta + 1 <= t_last;
        float      s0 = 0.0f, s1 = 0.0f;
        for (int h = 0; h < a.ih; ++h) {
            const float * const qs0 = a.iq + ((int64_t) ta * a.ih + h) * 128;
            const float * const qs1 = two ? qs0 + (int64_t) a.ih * 128 : qs0;
            float               q0[4], q1[4], d0[32], d1[32];
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                q0[k] = qs0[k * 32 + lane];
                q1[k] = qs1[k * 32 + lane];
            }
            Q4_UNROLL for (int p = 0; p < q4k_qsa_p4_bn; ++p) {
                const float4 k = reinterpret_cast<const float4 *>(s_K)[p * 32 + lane];
                d0[p] = q4x_fma(q0[3], k.w, q4x_fma(q0[2], k.z, q4x_fma(q0[1], k.y, q4x_fma(q0[0], k.x, 0.0f))));
                d1[p] = q4x_fma(q1[3], k.w, q4x_fma(q1[2], k.z, q4x_fma(q1[1], k.y, q4x_fma(q1[0], k.x, 0.0f))));
            }
            q4n_deal<16>(it, d0), q4n_deal<8>(it, d0), q4n_deal<4>(it, d0), q4n_deal<2>(it, d0), q4n_deal<1>(it, d0);
            q4n_deal<16>(it, d1), q4n_deal<8>(it, d1), q4n_deal<4>(it, d1), q4n_deal<2>(it, d1), q4n_deal<1>(it, d1);
            s0 = s0 + q4_max(d0[0], 0.0f) * a.wgt;
            s1 = s1 + q4_max(d1[0], 0.0f) * a.wgt;
        }
        if (p_out < pad) {
            float * const row = a.score + (int64_t) (ta - a.t0) * a.ld_score + p_out;
            row[0] = p_out < q4a_pools_visible(st.n_pools, st.n0 + ta, a.kp) ? s0 + 0.0f : q4k_ninf();
            if (two) {
                row[a.ld_score] =
                    p_out < q4a_pools_visible(st.n_pools, st.n0 + ta + 1, a.kp) ? s1 + 0.0f : q4k_ninf();
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
