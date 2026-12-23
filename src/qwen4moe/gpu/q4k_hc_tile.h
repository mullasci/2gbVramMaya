// Project Maya - qwen4moe
//
// gpu/q4k_hc_tile.h - the hyper-connection stream mixer by tiles: q4k_hc_up_mix (gpu/q4k_hc.h), bit for bit, for the
// shape the models have (four streams, a low rank of 256) and any number of tokens.
//
//   q4k_hc_up_mix_tile<NT, TYPE>   grid (ceil(n_embd / 8), ceil(T / 8)), NT = 128: 8 output elements of 8 tokens
//
// Why: q4k_hc_up_mix loads each gate row for every token where it lies, a byte or two at a time, its 256 values of x
// again for every gate, and lets one lane of 16 compute the sigmoids. On a GTX 1050 that reads the weights at a
// tenth of the memory's rate. Here a work-group
//   - copies its 8 rows of every stream into group-local memory with 16-byte loads and decodes each row once;
//   - copies the tokens' low-rank rows once, turned so that the 16 lanes, each reading its own 16 values, read
//     neighbouring places: no two of them wait for the same bank;
//   - leaves the gates in group-local memory and computes one sigmoid a thread.
// GTX 1050, 4 x 2048 rows in Q6_K: 54 us instead of 178 for one token, 400 us instead of 3650 for 22.
//
// Same bits: with 256 values the canonical order (GPU_DESIGN.md 5.3) gives each of the 16 lanes one segment of 16. The
// decoded values, the chain over them, q4_sum16, the sigmoid, and the streams added in order 0 .. 3 are those of
// q4k_hc_up_mix. tests/qwen4moe/gpu/test_hc.cpp holds it to the CPU twin.

#pragma once

#include "q4k_gemvf.h"
#include "q4k_hc.h"

#include <cstdint>

constexpr int q4k_hct_nt   = 128;  // 8 output elements, 16 lanes each
constexpr int q4k_hct_rows = q4k_hct_nt / 16;
constexpr int q4k_hct_cols = 8;    // the tokens a work-group mixes
constexpr int q4k_hct_hc   = 4;    // streams
constexpr int q4k_hct_rank = 256;  // values of a gate row: 16 segments of 16, one a lane

// the 16-byte words that cover a tile (the rows of one stream) at any 2-byte aligned address
Q4_HD constexpr int q4k_hct_words(uint64_t row_bytes, int rows) {
    return (int) (((uint64_t) rows * row_bytes + 30u) / 16u);
}

// the tiles q4f_fetch brings at once
Q4_HD constexpr int q4k_hct_fit(uint64_t row_bytes) {
    return q4f_kmax * q4k_hct_nt / q4k_hct_words(row_bytes, q4k_hct_rows);
}

// The streams staged at a time: 4, 2 or 1. 0: not even one tile fits (F32's rows).
Q4_HD constexpr int q4k_hct_per(uint64_t row_bytes) {
    return q4k_hct_fit(row_bytes) >= 4 ? 4 : q4k_hct_fit(row_bytes) >= 2 ? 2 : q4k_hct_fit(row_bytes);
}

// the types of the kernel: every decoder's (Q4_WTYPES) but F32
#define Q4_HCT_TYPES(X)                                                                          \
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(IQ3_S) X(IQ3_XXS) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) \
    X(IQ1_M) X(IQ1_S) X(BF16) X(F16) X(MXFP4) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q2_K) X(Q3_K)   \
    X(IQ4_NL) X(F8_E4M3) X(NVFP4)

// Lane l's 16 values of a gate row in group-local memory: q4d<TYPE>::run<16>'s, for Q6_K and Q8_0 with 16-bit loads in
// place of byte loads (the rows are 2-byte aligned). An integer u below 2^23 becomes a float without a conversion
// (which Pascal does at a quarter of its rate for additions): the bits of 2^23 + u, less 2^23.
template <uint32_t TYPE>
Q4_DEV void q4k_hct_values(const uint8_t * row, int l, float (&v)[16]) {
    if constexpr (TYPE == q4::T_Q6_K) {
        const uint16_t * w  = reinterpret_cast<const uint16_t *>(row);
        const float      ds = q4d_f16(w[104]) * (float) (int) (int8_t) row[192 + l];
        const int        h  = l >> 3, qq = (l >> 1) & 3, hi = l & 1;
        const uint16_t * ql = w + 32 * h + 16 * (qq & 1) + 8 * hi;
        const uint16_t * qh = w + 64 + 16 * h + 8 * hi;
        const int        ns = (qq >> 1) << 2, hs = 2 * qq;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = ql[k], b = qh[k];
            const uint32_t u0 = ((a >> ns) & 15u) | (((b >> hs) & 3u) << 4);
            const uint32_t u1 = ((a >> (8 + ns)) & 15u) | (((b >> (8 + hs)) & 3u) << 4);
            v[2 * k]     = ds * (q4_as_f32(0x4b000000u | u0) - 8388640.0f);  // 2^23 + 32
            v[2 * k + 1] = ds * (q4_as_f32(0x4b000000u | u1) - 8388640.0f);
        }
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const uint16_t * w = reinterpret_cast<const uint16_t *>(row + 34 * (l >> 1));
        const float      d = q4d_f16(w[0]);
        const uint16_t * q = w + 1 + 8 * (l & 1);
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = (uint32_t) q[k] ^ 0x8080u;  // the int8 codes + 128
            v[2 * k]         = d * (q4_as_f32(0x4b000000u | (u & 255u)) - 8388736.0f);  // 2^23 + 128
            v[2 * k + 1]     = d * (q4_as_f32(0x4b000000u | (u >> 8)) - 8388736.0f);
        }
    } else {
        constexpr int QK = q4d<TYPE>::QK, BYTES = q4d<TYPE>::BYTES;
        q4d<TYPE>::template run<16>(row + (uint64_t) (16 * l / QK) * BYTES, 16 * l % QK, v);
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hc_up_mix_tile(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == q4k_hct_nt, "q4k_hc_up_mix_tile: NT = 128 (eight 16-lane groups, one output element each)");
    constexpr int      G   = q4k_hct_rows, C = q4k_hct_cols, S = q4k_hct_hc;
    constexpr uint64_t rb  = (uint64_t) (q4k_hct_rank / q4d<TYPE>::QK) * (uint64_t) q4d<TYPE>::BYTES;
    constexpr int      per = q4k_hct_per(rb);
    static_assert(per > 0, "q4k_hc_up_mix_tile: the rows of this type do not fit");
    const int       tid   = it.tid();
    const int       rho   = q4_group16(it);
    const int       l     = q4_lane16(it);
    const int       r0    = G * it.bx();
    const int       t0    = C * it.by();
    const int       nrows = a.n_embd - r0 < G ? a.n_embd - r0 : G;
    const int       nt    = a.T - t0 < C ? a.T - t0 : C;
    const bool      live  = rho < nrows;
    const uint64_t  step  = (uint64_t) a.n_embd * rb;  // from a stream to the next
    const uint8_t * tile  = a.w_up.data + (uint64_t) r0 * rb;
    const uint32_t  len   = (uint32_t) ((uint64_t) nrows * rb);
    const int       n16   = q4k_hct_words(rb, nrows);
    unsigned char * xs    = lds + 16 * per * q4k_hct_words(rb, G);  // the tokens' low-rank rows: 1 KB each
    float *         gate  = reinterpret_cast<float *>(xs + 1024 * (a.T < C ? a.T : C));  // [tokens][S][G]

    q4f_w4 v[q4f_kmax];
    q4f_fetch<NT>(it, v, tile, step, per, len, n16);
    // values 4k .. 4k + 3 of a low-rank row are part k % 4 of lane k / 4's segment; they go to place 16 * part + lane
    const float * lo = a.lo + (int64_t) t0 * a.ldl;
    for (int i = tid; i < nt * 64; i += NT) {
        const int c = i >> 6, k = i & 63;
        q4f_st16(xs + 1024 * c + 16 * (16 * (k & 3) + (k >> 2)), q4f_ld16(lo + (int64_t) c * a.ldl + 4 * k));
    }
    for (int s0 = 0; s0 < S; s0 += per) {
        q4f_put<NT>(it, lds, v, per * n16);
        q4_sync(it);
        const uint8_t * first = tile + (uint64_t) s0 * step;
        if (s0 + per < S) {
            q4f_fetch<NT>(it, v, first + (uint64_t) per * step, step, per, len, n16);  // in flight meanwhile
        }
        // (Bounded by the argument's streams as well: with a count known at compile time this loop takes 79 registers
        // for Q8_0 instead of 64, and fewer work-groups fit on a multiprocessor.)
        for (int s = 0; s < per && s0 + s < a.hc; ++s) {
            float w[16];
            if (live) {
                const int lead = (int) ((uintptr_t) (first + (uint64_t) s * step) & 15u);
                q4k_hct_values<TYPE>(lds + 16 * s * n16 + lead + (uint64_t) rho * rb, l, w);
            }
            for (int c = 0; c < nt; ++c) {
                float acc = 0.0f;
                if (live) {
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        const q4f_w4 x = q4f_ld16(xs + 1024 * c + 16 * (16 * k + l));
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            acc = q4_fma(w[4 * k + m], q4_as_f32(x.v[m]), acc);
                        }
                    }
                }
                const float sum = q4_sum16(it, acc);  // every lane (rule R5), rows past the end included
                if (l == 0) {
                    gate[(c * S + s0 + s) * G + rho] = sum;
                }
            }
        }
        q4_sync(it);  // the next streams overwrite the tiles; after the last ones every gate is there
    }
    for (int i = tid; i < nt * S * G; i += NT) {
        const int r = i % G, s = i / G % S, t = t0 + i / (S * G);
        if (r < nrows) {
            const float x = a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + r0 + r];
            gate[i]       = x * q4x_sigmoid(gate[i] * a.w_up.scale);
        }
    }
    q4_sync(it);
    for (int i = tid; i < nt * G; i += NT) {
        const int r = i % G, c = i / G;
        if (r < nrows) {
            float sum = 0.0f;
            Q4_UNROLL
            for (int s = 0; s < S; ++s) {
                sum = sum + gate[(c * S + s) * G + r];
            }
            a.mixed[(int64_t) (t0 + c) * a.ldm + r0 + r] = sum * (1.0f / (float) S);
        }
    }
}

// The group-local memory of a launch, for the tokens a work-group has: a decode step then leaves room for more groups.
inline size_t q4k_hct_lds(const q4a_hc_mix & a) {
    const size_t tiles  = (size_t) (16 * q4k_hct_per(a.w_up.row_bytes) * q4k_hct_words(a.w_up.row_bytes, q4k_hct_rows));
    const size_t tokens = (size_t) (a.T < q4k_hct_cols ? a.T : q4k_hct_cols);
    return tiles + tokens * (1024 + (size_t) (q4k_hct_hc * q4k_hct_rows) * sizeof(float));
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher (gpu/q4g_hc.cu: CUDA, HIP and the emulation), with q4g_hc_up_mix's argument

#if !defined(Q4_GPU_SYCL)
// four streams of rank 256, rows that fit (F32's do not), the weight 2-byte and the low-rank rows 16-byte aligned
inline bool q4g_hc_up_mix_tile_supported(const q4a_hc_mix & a) {
    int qk = 0, bytes = 0;
    return a.hc == q4k_hct_hc && a.w_up.n_in == q4k_hct_rank && a.T >= 1 && q4d_block_of(a.w_up.type, qk, bytes) &&
           a.w_up.data != nullptr && (a.w_up.row_bytes & 1u) == 0u && ((uintptr_t) a.w_up.data & 1u) == 0u &&
           q4k_hct_per(a.w_up.row_bytes) > 0 && ((uintptr_t) a.lo & 15u) == 0u && a.ldl % 4 == 0;
}
void q4g_hc_up_mix_tile(q4g_stream_t s, const q4a_hc_mix & a);
void q4g_hc_tile_check();  // at context creation (rule R4)
#endif
