// Project Maya - qwen4moe
//
// gpu/q4k_dec_q5_wide.h - the shared expert's decode products of Q5_K weights with 16-byte loads and the inputs in
// group-local memory: the bits of q4k_dec_q5k and q4k_shexp_gu_swiglu_q5k (gpu/q4k_dec_mm.h).
//
//   q4k_dec_q5k_wide<G, STEPS, TC, PAIR>   grid (work-groups), NT = 256: `per` rows of 256 G STEPS values, TC columns.
//                                          PAIR: the rows of the gate and of the up matrix, and silu(gate) * up
//
// Why: those kernels give a work-group two or four rows, and each loads all the inputs from global memory again, 8 KB
// beside the 2.8 KB of its weights, which it reads 4 bytes at a time. A GTX 1050 reads the weights at 17 to 21 GB/s
// that way, where its memory gives 104. Here the rows are shared evenly among two work-groups a multiprocessor, each
// with one copy of the inputs.
//
// Which bytes, and why the bits stay the same
//   - Those kernels have 32 chains for each of the G groups of a row: a chain takes its 8 values of block gi, then of
//     block gi + G, and so on, acc = acc + dot. A thread here loads 16 bytes of codes, those of four neighbouring
//     lanes, and keeps their four chains; every operation of a dot is the same, in the same order.
//   - q4_sum16 adds the lanes 8 apart, then 4, 2 and 1. The first two are exchanges between threads, the last two lie
//     within one. The 2 G sums of a row go through group-local memory and are added in their order.
// tests/qwen4moe/gpu/test_dec_q8_wide.cpp (q5_*) holds it to them.

#pragma once

#include "q4k_dec_mm.h"
#include "q4k_gemvx_wide.h"  // q4x_rd16, q4x_rd16u, q4x_pick

#include <cstdint>

constexpr int q4d_q5w_nt   = 256;
constexpr int q4d_q5w_most = 256;  // the rows a work-group takes at most

// what a thread reads of a block: the factors and scales, bit 4 and bits 0 .. 3 of its codes
struct q4d_q5w_words {
    q4x_w4 head, high, low;
};
Q4_DEV void q4d_q5w_load(const uint8_t * b, int p, q4d_q5w_words & w) {
    w.head = q4x_rd16u(b);
    w.high = q4x_rd16u(b + 16 + 16 * (p & 1));
    w.low  = q4x_rd16u(b + 48 + 16 * p);
}

// Where the 16-byte word w of the inputs lies: the eight threads of a block read eight different sets of banks.
Q4_HD constexpr int q4d_q5w_place(int w) {
    return w ^ ((w >> 4) & 3);
}

template <int G, int STEPS, int TC, bool PAIR>
Q4_DEV void q4k_dec_q5k_wide(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & up, float * y,
                             int per) {
    static_assert((G == 2 || G == 4) && (TC == 1 || TC == 2) && STEPS >= 1, "q4k_dec_q5k_wide: G is 2 or 4, TC 1 or 2");
    constexpr int      n = 256 * G * STEPS, M = PAIR ? 2 : 1;
    constexpr int      team  = q4d_q5w_nt / (8 * G);  // the rows a work-group computes at a time, 8 G threads each
    constexpr uint32_t rb    = 176 * G * STEPS;
    const int          tid   = it.tid();
    const int          p     = tid & 7, gi = (tid >> 3) % G, rho = tid / (8 * G);
    const int          first = it.bx() * per, left = a.w.n_out - first, rows = left < per ? left : per;
    float *            xs    = reinterpret_cast<float *>(lds);  // [TC][n]
    float *            red   = xs + TC * n;                     // [per][M][TC][2 G]
    const uint8_t *    base[2] = {a.w.data, PAIR ? up.w.data : nullptr};

    // In the last turn threads may have no row left: they go along with the last one and store nothing (rule R5, every
    // lane of a sub-group exchanges).
    auto fetch = [&](int r, int k, q4d_q5w_words (&w)[M]) {
        r = r < rows ? r : rows - 1;
        Q4_UNROLL
        for (int m = 0; m < M; ++m) {
            q4d_q5w_load(base[m] + (uint64_t) (uint32_t) (first + r) * rb + 176 * (gi + G * k), p, w[m]);
        }
    };
    q4d_q5w_words w[M];
    fetch(rho, 0, w);  // on its way while the inputs are staged
    for (int i = tid; i < n / 4; i += q4d_q5w_nt) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * x = a.x + (int64_t) t * a.ldx;
            *reinterpret_cast<float4 *>(xs + t * n + 4 * q4d_q5w_place(i)) = q4x_rd16(x + 4 * i);
        }
    }
    q4_sync(it);

    const int j64 = p >> 1, s0 = 2 * j64, s8 = 16 * (j64 & 1);
    for (int turn = 0; turn < rows; turn += team) {
        const int r = turn + rho;
        float acc[M][TC][4];
        Q4_UNROLL
        for (int i = 0; i < 4 * M * TC; ++i) {
            acc[i / (4 * TC)][i / 4 % TC][i % 4] = 0.0f;
        }
        Q4_UNROLL
        for (int k = 0; k < STEPS; ++k) {
            q4d_q5w_words c[M];
            Q4_UNROLL
            for (int m = 0; m < M; ++m) {
                c[m] = w[m];
            }
            // the next block's bytes are on their way while this one is computed: after the last, the next row's
            if (k + 1 < STEPS) {
                fetch(r, k + 1, w);
            } else if (turn + team < rows) {
                fetch(r + team, 0, w);
            }
            float x[TC][4][8];  // the inputs of lane i: four for the low codes, four for the high ones
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const int    at = 64 * (gi + G * k) + 16 * j64 + 4 * (p & 1) + i;
                    const q4f_w4 l = q4f_ld16(xs + t * n + 4 * q4d_q5w_place(at));
                    const q4f_w4 h = q4f_ld16(xs + t * n + 4 * q4d_q5w_place(at + 8));
                    Q4_UNROLL
                    for (int e = 0; e < 4; ++e) {
                        x[t][i][e]     = q4_as_f32(l.v[e]);
                        x[t][i][4 + e] = q4_as_f32(h.v[e]);
                    }
                }
            }
            Q4_UNROLL
            for (int m = 0; m < M; ++m) {
                // q4d_k4_scale_min for 32 values and for the 32 after them
                const uint32_t * h  = c[m].head.v;
                const uint32_t   v0 = h[1] >> s8, v1 = h[2] >> s8, v2 = h[3] >> s8;
                uint32_t         sc = v0 & 0x3f3fu, mn = v1 & 0x3f3fu;
                if (j64 >= 2) {
                    sc = (v2 & 0x0f0fu) | ((v0 >> 2) & 0x3030u);
                    mn = ((v2 >> 4) & 0x0f0fu) | ((v1 >> 2) & 0x3030u);
                }
                const float d    = q4_f16_to_f32((uint16_t) (h[0] & 0xffffu));
                const float dmin = q4_f16_to_f32((uint16_t) (h[0] >> 16));
                const float dsc0 = d * (float) (int) (sc & 0xffu), dsc1 = d * (float) (int) ((sc >> 8) & 0xffu);
                const float dmn0 = -(dmin * (float) (int) (mn & 0xffu));
                const float dmn1 = -(dmin * (float) (int) ((mn >> 8) & 0xffu));
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const uint32_t q = c[m].low.v[i], b4 = c[m].high.v[i];
                    // the lanes' bit of every byte goes to its bit 4; what is above that is the neighbours'
                    const uint32_t ql = q4x_pick(q, q4x_funnel(b4, b4, (s0 + 28) & 31), 0x0f0f0f0fu) & 0x1f1f1f1fu;
                    const uint32_t qh = q4x_pick(q >> 4, q4x_funnel(b4, b4, (s0 + 29) & 31), 0x0f0f0f0fu) & 0x1f1f1f1fu;
                    float          f[8];
                    Q4_UNROLL
                    for (int e = 0; e < 4; ++e) {
                        f[e]     = (float) (uint8_t) (ql >> (8 * e));
                        f[4 + e] = (float) (uint8_t) (qh >> (8 * e));
                    }
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        const float * v = x[t][i];  // q4d_q5k_dot_decoded
                        const float   sl = (v[0] + v[1]) + (v[2] + v[3]), sh = (v[4] + v[5]) + (v[6] + v[7]);
                        float         lo = f[0] * v[0], hi = f[4] * v[4];
                        Q4_UNROLL
                        for (int e = 1; e < 4; ++e) {
                            lo = q4_fma(f[e], v[e], lo);
                            hi = q4_fma(f[4 + e], v[4 + e], hi);
                        }
                        float dot    = dsc0 * lo;
                        dot          = q4_fma(dmn0, sl, dot);
                        dot          = q4_fma(dsc1, hi, dot);
                        dot          = q4_fma(dmn1, sh, dot);
                        acc[m][t][i] = acc[m][t][i] + dot;
                    }
                }
            }
        }
        Q4_UNROLL
        for (int m = 0; m < M; ++m) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                float s[4];
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    s[i] = acc[m][t][i] + q4_shfl_xor(it, acc[m][t][i], 2);
                    s[i] = s[i] + q4_shfl_xor(it, s[i], 1);
                }
                if ((p & 3) == 0 && r < rows) {
                    red[2 * G * (TC * (M * r + m) + t) + 2 * gi + (p >> 2)] = (s[0] + s[2]) + (s[1] + s[3]);
                }
            }
        }
    }
    q4_sync(it);
    for (int i = tid; i < rows * TC; i += q4d_q5w_nt) {
        const int r = i / TC, t = i % TC;
        float     v[M];
        Q4_UNROLL
        for (int m = 0; m < M; ++m) {
            const float * s = red + 2 * G * (TC * (M * r + m) + t);
            v[m]            = s[0];
            Q4_UNROLL
            for (int k = 1; k < 2 * G; ++k) {
                v[m] = v[m] + s[k];
            }
        }
        if constexpr (PAIR) {
            y[(int64_t) t * a.w.n_out + first + r] = q4x_silu(v[0]) * v[1];
        } else {
            q4k_mm_store<q4::T_Q5_K>(a, first + r, t, v[0]);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side (gpu/q4g_dec_mm.cu)

inline int q4d_q5w_rows(int n_out, int groups) {
    const int per = (n_out + groups - 1) / groups;
    return per < q4d_q5w_most ? per : q4d_q5w_most;
}

// A launch this kernel can take, of rows in g groups: the two shapes of a shared expert, one or two columns as they
// lie, one weight and the inputs on 16-byte boundaries.
inline bool q4d_q5w_takes(const q4a_mm & a, int g, bool pair) {
    return a.w.type == q4::T_Q5_K && a.w.n_in == (pair ? 2048 : 512) && g == (pair ? 4 : 2) && a.w.n_out > 0 &&
           a.w.row_bytes == (uint64_t) a.w.n_in / 256 * 176 && (a.T == 1 || a.T == 2) && a.w.experts == nullptr &&
           a.w.data != nullptr && ((uintptr_t) a.w.data & 15u) == 0u && a.cols == nullptr &&
           ((uintptr_t) a.x & 15u) == 0u && a.ldx % 4 == 0;
}
