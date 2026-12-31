// Project Maya - qwen4moe
//
// gpu/q4k_gemvf_wide.h - the fast GEMV of a Q6_K weight in whole numbers held in floats, with 8-byte loads: the bits of
// q4k_gemvf_direct<64, Q6_K, 2> (gpu/q4k_gemvf.h) at both activation codes.
//
//   q4k_gemvf_q6k_wide<NT, TC>   grid (n_out / (NT / 8), T / TC): rows of 8 threads each and TC columns. NT = 128 for
//                                one column, 256 for two
//
// Why: that kernel sums products of 8-bit codes with q4_dp4a, which Pascal has no instruction for, twice for every
// weight (the high and the low code of an activation), and loads both codes from global memory for every row. A GTX
// 1050 reads the weights of the attention at 41 to 45 GB/s that way, where its memory gives 104.
//
// Why the bits stay the same
//   - An activation's codes h and l stand for the whole number 254 h + l. The integer kernel computes, for the 16
//     weights q of a scale, 254 sum(q h) + sum(q l), which is sum(q (254 h + l)). With |q| <= 32 and codes of any
//     int8 value it is at most 16 * 32 * (254 * 128 + 128) = 16,711,680, below 2^24. So every partial sum is a whole
//     number that a float holds, no fused multiply-add rounds, and the order of the additions does not matter.
//   - From there on the operations are q4k_gemvf_direct's: v = fma(s1, sum1, s0 * sum0) for 32 values, the chain
//     acc = fma(ds, v, acc) over the units u = l, l + 16, ..., and q4_sum16 over the 16 lanes l.
//
// Who does what: a row's blocks alternate between two groups (gi) of four threads. Block b starts 2 (b % 4) bytes past
// an 8-byte boundary, so a thread's words hold its half of 16 values turned by b % 4 pairs, as in q4k_gemvx_q6k_wide;
// the inputs are staged in that order. Turning them changes no sum of 16. Two exchanges within the four threads then
// give every thread the whole sums of two of the block's eight units, whose chains it keeps.
//
// The inputs of two columns of 4096 values take 33 KB of group-local memory, so a multiprocessor of a GTX 1050 holds
// one work-group. It has 256 threads then, not 128: too few of them leave the memory waiting.
// tests/qwen4moe/gpu/test_gemvf.cpp (q6k_wide) holds it to q4k_gemvf.

#pragma once

#include "q4k_dec_q8_wide.h"  // q4d_i8_first, q4d_i8_second
#include "q4k_gemvf.h"
#include "q4k_gemvx_wide.h"  // the loads of a block, and the places of the inputs

#include <cstdint>

constexpr int q4f_wide_nt   = 128;
constexpr int q4f_wide_nt2  = 256;  // with two columns
constexpr int q4f_wide_rows = q4f_wide_nt / 8;

// the codes at bits 0 .. 5 of a word's bytes, less 32, as floats (the other bits are ignored)
Q4_DEV void q4f_q6k_low(uint32_t t, float (&w)[4]) {
    const uint32_t r = q4x_funnel(t, t, 16);
    w[0] = q4_as_f32(q4x_mask_or(r, 0x003f0000u, 0x43000000u)) - 160.0f;    // 2^7 + 32
    w[1] = q4_as_f32(q4x_mask_or(t, 0x00003f00u, 0x47000000u)) - 32800.0f;  // 2^15 + 32
    w[2] = q4_as_f32(q4x_mask_or(t, 0x003f0000u, 0x43000000u)) - 160.0f;
    w[3] = q4_as_f32(q4x_mask_or(r, 0x00003f00u, 0x47000000u)) - 32800.0f;
}

// the same for codes at bits 2 .. 7
Q4_DEV void q4f_q6k_high(uint32_t t, float (&w)[4]) {
    const uint32_t r = t >> 16;
    w[0] = q4_as_f32(q4x_mask_or(t, 0x000000fcu, 0x4a000000u)) - 2097184.0f;  // 2^21 + 32
    w[1] = q4_as_f32(q4x_mask_or(t, 0x0000fc00u, 0x46000000u)) - 8224.0f;     // 2^13 + 32
    w[2] = q4_as_f32(q4x_mask_or(r, 0x000000fcu, 0x4a000000u)) - 2097184.0f;
    w[3] = q4_as_f32(q4x_mask_or(r, 0x0000fc00u, 0x46000000u)) - 8224.0f;
}

template <int NT, int TC>
Q4_DEV void q4k_gemvf_q6k_wide(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert((TC == 1 && NT == q4f_wide_nt) || (TC == 2 && NT == q4f_wide_nt2),
                  "q4k_gemvf_q6k_wide: NT is 128 for one column, 256 for two");
    const int n    = a.w.n_in;
    const int nb   = n / 256;  // blocks a row, a multiple of 4
    const int nu   = n / 32;
    const int tid  = it.tid();
    const int part = tid & 1, half = (tid >> 1) & 1, gi = (tid >> 2) & 1;
    const int r    = (it.bx() - bx0) * (NT / 8) + (tid >> 3);
    const int t0   = it.by() * TC;
    float *   xs   = reinterpret_cast<float *>(lds);  // [TC][n]
    float *   ds   = xs + TC * n;                     // [TC][nu]

    const uint8_t * row = a.w.data + (uint64_t) r * a.w.row_bytes;
    // block b: from 2 (b % 4) bytes before it on
    auto fetch = [&](int b, q4x_q6k_words & w) {
        const uint8_t * p = row + 840 * (b >> 2) + 208 * (b & 3);
        q4x_q6k_load(p + 16 * half + 8 * part, p + 192, part == 0 && (b & 3) != 0, w);
    };
    q4x_q6k_words w;
    fetch(gi, w);  // on its way while the inputs are staged

    // Values 4 i .. 4 i + 3: the high codes are word i % 8 of a unit's first half, the low ones of its second
    Q4_UNROLL
    for (int c = 0; c < TC; ++c) {
        const float *    x = a.x + (int64_t) q4k_mm_col(a, t0 + c < a.T ? t0 + c : t0) * a.ldx;
        const uint32_t * q = reinterpret_cast<const uint32_t *>(x);
        Q4_UNROLL
        for (int e = 0; e < 256 / NT; ++e) {
            const int i = tid + e * NT, g = (i >> 6) & 3, pr = 2 * (i & 3);
            float *   to = xs + c * n + 16 * (i >> 2);
            const int p0 = q4x_wide_pair(pr, g), p1 = q4x_wide_pair(pr + 1, g), at = 16 * (i >> 3) + (i & 7);
            for (int k = 0; k < nb / 4; ++k) {
                const uint32_t h = q[512 * k + at], l = q[512 * k + at + 8];
                *reinterpret_cast<float2 *>(to + 1024 * k + p0) =
                    make_float2(q4_fma(254.0f, q4d_i8_first(h), q4d_i8_first(l)),
                                q4_fma(254.0f, q4d_i8_second(h), q4d_i8_second(l)));
                *reinterpret_cast<float2 *>(to + 1024 * k + p1) =
                    make_float2(q4_fma(254.0f, q4d_i8_first(h >> 16), q4d_i8_first(l >> 16)),
                                q4_fma(254.0f, q4d_i8_second(h >> 16), q4d_i8_second(l >> 16)));
            }
        }
        for (int i = tid; i < nu; i += NT) {
            ds[c * nu + i] = x[2 * (n / 4) + i];
        }
    }
    q4_sync(it);

    float acc[TC][2];  // the lanes 8 gi + 4 h + 2 half + part
    Q4_UNROLL
    for (int z = 0; z < TC; ++z) {
        acc[z][0] = acc[z][1] = 0.0f;
    }
    for (int b0 = gi; b0 < nb; b0 += 4) {
        Q4_UNROLL
        for (int turn = 0; turn < 2; ++turn) {
            const int      b = b0 + 2 * turn, g = gi + 2 * turn;
            const bool     wraps = part == 0 && g > 0;
            const uint32_t from0 = !wraps ? 0u : g == 1 ? 0x0000ffffu : 0xffffffffu;
            const uint32_t from1 = wraps && g == 3 ? 0x0000ffffu : 0u;
            uint32_t       v[6][2], t[5];
            Q4_UNROLL
            for (int m = 0; m < 6; ++m) {
                v[m][0] = q4x_pick(w.next[m].v[0], w.w[m].v[0], from0);
                v[m][1] = q4x_pick(w.next[m].v[1], w.w[m].v[1], from1);
            }
            Q4_UNROLL
            for (int i = 0; i < 5; ++i) {
                const int j = i + turn;
                t[i]        = w.tail[j >> 1].v[j & 1];
            }
            if (b + 2 < nb) {  // the next block's bytes are on their way while this one is computed
                fetch(b + 2, w);
            }
            const float d = q4_f16_to_f32((uint16_t) ((t[4] >> (16 * gi)) & 0xffffu));

            const float * xb = xs + 1024 * (b >> 2) + 256 * g + 16 * half;
            float         sum[TC][2][4];  // of this thread's eight weights in unit 4 h + j
            Q4_UNROLL
            for (int h = 0; h < 2; ++h) {
                Q4_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint32_t l0 = v[2 * h][i], l1 = v[2 * h + 1][i], q = v[4 + h][i];
                    float          f[4][4];
                    q4f_q6k_low(q4x_pick(l0, q << 4, 0x0f0f0f0fu), f[0]);
                    q4f_q6k_low(q4x_pick(l1, q << 2, 0x0f0f0f0fu), f[1]);
                    q4f_q6k_low(q4x_pick(l0 >> 4, q, 0x0f0f0f0fu), f[2]);
                    q4f_q6k_high(q4x_pick(l1 >> 2, q, 0x3c3c3c3cu), f[3]);
                    const float * xw = xb + 128 * h + 4 * q4x_wide_word(2 * part + i, g);
                    Q4_UNROLL
                    for (int z = 0; z < TC; ++z) {
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            const q4f_w4 in = q4f_ld16(xw + z * n + 32 * j);
                            float        y  = i == 0 ? 0.0f : sum[z][h][j];
                            Q4_UNROLL
                            for (int m = 0; m < 4; ++m) {
                                y = q4_fma(f[j][m], q4_as_f32(in.v[m]), y);
                            }
                            sum[z][h][j] = y;
                        }
                    }
                }
            }
            Q4_UNROLL
            for (int h = 0; h < 2; ++h) {
                // the scales of this thread's unit, j = 2 half + part
                const uint32_t s2 = q4x_funnel(half != 0 ? t[2 * h + 1] : t[2 * h],
                                               half != 0 ? t[2 * h + 2] : t[2 * h + 1], 16 * gi) >> (16 * part);
                const float    s0 = d * (float) (int) (int8_t) (s2 & 0xffu);
                const float    s1 = d * (float) (int) (int8_t) ((s2 >> 8) & 0xffu);
                Q4_UNROLL
                for (int z = 0; z < TC; ++z) {
                    float e[2];  // units j = part and 2 + part, the sums of this thread's half
                    Q4_UNROLL
                    for (int m = 0; m < 2; ++m) {
                        const float even = sum[z][h][2 * m], odd = sum[z][h][2 * m + 1];
                        e[m] = (part != 0 ? odd : even) + q4_shfl_xor(it, part != 0 ? even : odd, 1);
                    }
                    const float own = half != 0 ? e[1] : e[0], other = q4_shfl_xor(it, half != 0 ? e[0] : e[1], 2);
                    const float u = q4_fma(s1, half != 0 ? own : other, s0 * (half != 0 ? other : own));
                    acc[z][h]     = q4_fma(ds[z * nu + 8 * b + 4 * h + 2 * half + part], u, acc[z][h]);
                }
            }
        }
    }

    // q4_sum16: 8 apart are the two groups, 4 the two chains of a thread, 2 the halves, 1 the parts
    Q4_UNROLL
    for (int z = 0; z < TC; ++z) {
        const float s8 = acc[z][0] + q4_shfl_xor(it, acc[z][0], 4), s12 = acc[z][1] + q4_shfl_xor(it, acc[z][1], 4);
        float       s  = s8 + s12;
        s              = s + q4_shfl_xor(it, s, 2);
        s              = s + q4_shfl_xor(it, s, 1);
        if ((tid & 7) == 0 && t0 + z < a.T) {
            q4k_mm_store<q4::T_Q6_K>(a, r, t0 + z, s);
        }
    }
}

// the columns computed at once: two when the rows fill work-groups of 256 threads
inline int q4f_wide_cols(const q4a_mm & a) {
    return a.T > 1 && a.w.n_out % (q4f_wide_nt2 / 8) == 0 ? 2 : 1;
}
inline size_t q4f_wide_lds(const q4a_mm & a, int tc) {
    return (size_t) tc * (size_t) (a.w.n_in + a.w.n_in / 32) * sizeof(float);
}

// A launch this kernel can take, at 16-bit activations: Q6_K rows of up to 4096 values in whole sets of four blocks,
// whole work-groups of rows, one weight on an 8-byte boundary.
inline bool q4f_wide_takes(const q4a_mm & a, int prec) {
    return prec == 2 && a.w.type == q4::T_Q6_K && a.w.n_in >= 1024 && a.w.n_in <= 4096 && a.w.n_in % 1024 == 0 &&
           a.w.n_out > 0 && a.w.n_out % q4f_wide_rows == 0 && a.T >= 1 && a.T <= 8 && a.w.experts == nullptr &&
           a.w.data != nullptr && ((uintptr_t) a.w.data & 7u) == 0u && a.w.row_bytes == (uint64_t) a.w.n_in / 256 * 210;
}
