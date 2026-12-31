// Project Maya - qwen4moe
//
// gpu/q4k_gemvx_wide.h - the exact fast GEMV of a Q6_K weight with 8-byte loads: the bits of q4k_gemvx_q6k_t1<256, 4>
// (gpu/q4k_gemvx.h), for the shapes that kernel is launched with at four 32-lane groups a row.
//
//   q4k_gemvx_q6k_wide<NT, TC>   grid (n_out / (NT / 16), T / TC): rows of 16 threads each. NT = 128 for one column,
//                                8 rows; NT = 256 for two, 16 rows
//
// Why: a thread of q4k_gemvx_q6k_t1 runs one lane, with a load for every byte: 15 loads and 148 instructions for its 8
// values of a block. A GTX 1050 can neither start so many loads (a multiprocessor about 11 threads' a cycle, of one
// byte as of four) nor issue so many instructions, and reads the weights at 25 GB/s where its memory gives 104. Here a
// thread runs eight lanes: it loads 8 bytes at a time and decodes the four codes of a word together, 374 instructions
// for its 64 values.
// With two columns, a token and a draft to verify, the weights are read and decoded once: 4096 x 2048 takes 111 us
// instead of 163. The inputs of two columns need twice the group-local memory, so 16 rows share them, not 8.
//
// Which bytes, and why the bits stay the same
//   - Group gi (0 .. 3) of a row has the blocks gi, gi + 4, ... of 210 bytes each, so every one of them starts 2 gi
//     bytes past an 8-byte boundary. Half of a group, 16 lanes, shares its scales and reads 16 bytes in a row. The
//     words at the boundaries hold these lanes turned by 2 gi: slot s of the half is lane (s - 2 gi) mod 16, and the
//     first 2 gi slots come from the word after the half's two. Thread `part` of a half takes slots 8 part to
//     8 part + 7.
//   - The inputs are staged in the order of the slots.
//   - The sum of 16 lanes adds lanes 8 apart, then 4, 2 and 1. Turning the lanes changes no pair, so it is taken over
//     the slots.
//   - A weight is scale * (code - 32), an integer below 2^13, exact in a float. A code u at bit b of a word becomes
//     the float f = 2^(23 - b) + u with two masks and no conversion (Pascal converts at a quarter of its rate for
//     additions), and scale * f - scale * (2^(23 - b) + 32) is the weight in one fused operation. Nothing is rounded:
//     the product on the right needs at most 24 bits for b >= 1, and the result is that integer.
// tests/qwen4moe/gpu/test_gemvx.cpp (q6k_wide) holds it to q4k_gemvx_q6k_t1.
//
//   q4k_gemvx_q5k_wide<NT, TC>   grid (n_out / 16, T / TC), NT = 256: 16 rows of 2048 values of Q5_K, 16 threads each,
//                                and TC columns: the bits of q4k_gemvx with a group of 16 lanes a row
//
// Why: q4k_gemvx_tiled_entry (gpu/q4g_gemvx.cu) copies the weights of 8 rows to group-local memory beside the inputs.
// With two columns, a token and a draft to verify, that is 27 KB, so a GTX 1050's multiprocessor holds one work-group
// of 128 threads and waits for memory most of the time. A block of Q5_K has 176 bytes: 16-byte loads take it as it
// lies, eight threads the same scales and high bits, and only the inputs are staged, once for 16 rows. 12,288 rows take
// 227 us instead of 305, and with two columns 284 instead of 503. The arithmetic is that kernel's, but for a weight
// scale * code - offset: the product has at most 22 bits (11 of the block's factor, 6 of the scale, 5 of the code), so
// it is exact, and one fused operation rounds the same number once. (Codes made floats by bits, as above, were slower
// here: the conversion takes a byte out of a word by itself.)
// tests/qwen4moe/gpu/test_gemvx.cpp (q5k_wide) holds it to q4k_gemvx.

#pragma once

#include "q4k_gemvx.h"

#include <cstdint>

constexpr int q4x_wide_nt   = 128;
constexpr int q4x_wide_rows = q4x_wide_nt / 16;
constexpr int q4x_wide_nt2  = 256;  // with two columns

// Read-only global memory, 8 and 16 bytes at a time. Pascal keeps such loads in L1 where it takes plain ones past it.
// The emulation refuses an address off their boundary, as a device would.
#if defined(Q4_GPU_EMU)
#    define Q4X_BOUNDARY(p, n) q4emu::tl_engine->check_boundary(p, n)
#else
#    define Q4X_BOUNDARY(p, n) ((void) 0)
#endif
struct q4x_w2 {
    uint32_t v[2];
};
Q4_DEV q4x_w2 q4x_rd8(const uint8_t * p) {
    Q4X_BOUNDARY(p, 8);
#if defined(Q4_GPU_CUDA)
    const uint2 u = __ldg(reinterpret_cast<const uint2 *>(p));
#else
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
#endif
    return {{u.x, u.y}};
}
Q4_DEV float4 q4x_rd16(const float * p) {
    Q4X_BOUNDARY(p, 16);
#if defined(Q4_GPU_CUDA)
    return __ldg(reinterpret_cast<const float4 *>(p));
#else
    return *reinterpret_cast<const float4 *>(p);
#endif
}

struct q4x_w4 {
    uint32_t v[4];
};
Q4_DEV q4x_w4 q4x_rd16u(const uint8_t * p) {
    Q4X_BOUNDARY(p, 16);
#if defined(Q4_GPU_CUDA)
    const uint4 u = __ldg(reinterpret_cast<const uint4 *>(p));
    return {{u.x, u.y, u.z, u.w}};
#else
    const uint32_t * u = reinterpret_cast<const uint32_t *>(p);
    return {{u[0], u[1], u[2], u[3]}};
#endif
}

// Two three-input operations and a shift over two words, each one instruction. Written in C the compiler takes two for
// the first two when the mask is a number, and this kernel is held up by the instructions it has to issue.
Q4_DEV uint32_t q4x_mask_or(uint32_t a, uint32_t mask, uint32_t bits) {  // (a & mask) | bits
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(mask), "r"(bits));
    return r;
#else
    return (a & mask) | bits;
#endif
}
Q4_DEV uint32_t q4x_pick(uint32_t a, uint32_t b, uint32_t mask) {  // the bits of a under the mask, else those of b
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(mask));
    return r;
#else
    return (a & mask) | (b & ~mask);
#endif
}
Q4_DEV uint32_t q4x_funnel(uint32_t lo, uint32_t hi, int s) {  // the low word of (hi : lo) >> s, 0 <= s < 32
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, s);
#else
    return (uint32_t) ((((uint64_t) hi << 32) | lo) >> s);
#endif
}

// a scale, and its products with 2^(23 - bit) + 32 for the two places a code has in a word below
struct q4x_q6k_scale {
    float s, lo, hi;
};

// the weights of the four codes of a word at bits 0 .. 5 of its bytes (the others are ignored)
Q4_DEV void q4x_q6k_low(uint32_t t, const q4x_q6k_scale & c, float (&w)[4]) {
    const uint32_t r = q4x_funnel(t, t, 16);  // the outer bytes go to where the inner ones are, bits 8 and 16
    w[0] = q4_fma(q4_as_f32(q4x_mask_or(r, 0x003f0000u, 0x43000000u)), c.s, -c.hi);  // 2^7 + code
    w[1] = q4_fma(q4_as_f32(q4x_mask_or(t, 0x00003f00u, 0x47000000u)), c.s, -c.lo);  // 2^15 + code
    w[2] = q4_fma(q4_as_f32(q4x_mask_or(t, 0x003f0000u, 0x43000000u)), c.s, -c.hi);
    w[3] = q4_fma(q4_as_f32(q4x_mask_or(r, 0x00003f00u, 0x47000000u)), c.s, -c.lo);
}

// the same for codes at bits 2 .. 7
Q4_DEV void q4x_q6k_high(uint32_t t, const q4x_q6k_scale & c, float (&w)[4]) {
    const uint32_t r = t >> 16;
    w[0] = q4_fma(q4_as_f32(q4x_mask_or(t, 0x000000fcu, 0x4a000000u)), c.s, -c.lo);  // 2^21 + code
    w[1] = q4_fma(q4_as_f32(q4x_mask_or(t, 0x0000fc00u, 0x46000000u)), c.s, -c.hi);  // 2^13 + code
    w[2] = q4_fma(q4_as_f32(q4x_mask_or(r, 0x000000fcu, 0x4a000000u)), c.s, -c.lo);
    w[3] = q4_fma(q4_as_f32(q4x_mask_or(r, 0x0000fc00u, 0x46000000u)), c.s, -c.hi);
}

// what a thread reads of a block: its word of every run of 32 values in a plane (four of low bits, two of high bits),
// the word after the half's where slots of its own lie there, and 24 bytes with the 16 scales and the block's factor
struct q4x_q6k_words {
    q4x_w2 w[6], next[6], tail[3];
};

Q4_DEV void q4x_q6k_load(const uint8_t * words, const uint8_t * tail, bool wraps, q4x_q6k_words & b) {
    Q4_UNROLL
    for (int m = 0; m < 6; ++m) {
        b.w[m]    = q4x_rd8(words + 32 * m);
        b.next[m] = {{0u, 0u}};
        if (wraps) {
            b.next[m] = q4x_rd8(words + 32 * m + 16);
        }
    }
    Q4_UNROLL
    for (int k = 0; k < 3; ++k) {
        b.tail[k] = q4x_rd8(tail + 8 * k);
    }
}

// Where the inputs are staged. Eight pairs of them go with a half; group gi has them turned by gi pairs (the slots),
// then its four 16-byte words by gi words, so that eight neighbouring threads (two groups, both halves, both parts)
// read eight different sets of banks at a time.
Q4_HD constexpr int q4x_wide_word(int word, int gi) {
    return (word + gi) & 3;
}
Q4_HD constexpr int q4x_wide_pair(int pair, int gi) {  // the place, in floats, of pair 0 .. 7 of a half
    const int slots = (pair + gi) & 7;
    return 4 * q4x_wide_word(slots >> 1, gi) + 2 * (slots & 1);
}

template <int NT, int TC>
Q4_DEV void q4k_gemvx_q6k_wide(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == (TC == 1 ? q4x_wide_nt : q4x_wide_nt2) && (TC == 1 || TC == 2),
                  "q4k_gemvx_q6k_wide: NT is 128 for one column, 256 for two");
    const int n    = a.w.n_in;
    const int nb   = n / 1024;  // the blocks of a group
    const int tid  = it.tid();
    const int part = tid & 1, half = (tid >> 1) & 1, gi = (tid >> 2) & 3, rho = tid >> 4;
    const int r    = it.bx() * (NT / 16) + rho;
    const int t0   = it.by() * TC;
    float *   xs   = reinterpret_cast<float *>(lds);  // [TC][n]
    float *   red  = xs + TC * n;                     // [TC][rows][8]
    // the slots that the word after the half has: the first 2 gi bytes, all of them part 0's
    const bool     wraps = part == 0 && gi > 0;
    const uint32_t from0 = !wraps ? 0u : gi == 1 ? 0x0000ffffu : 0xffffffffu;
    const uint32_t from1 = wraps && gi == 3 ? 0x0000ffffu : 0u;

    const uint8_t * p     = a.w.data + (uint64_t) r * a.w.row_bytes + 208 * gi;  // 2 gi bytes before block gi
    const uint8_t * words = p + 16 * half + 8 * part;
    const uint8_t * tail  = p + 192;
    q4x_q6k_words   b;
    q4x_q6k_load(words, tail, wraps, b);  // on its way while the inputs are staged

    // Values 4 i .. 4 i + 3, two pairs. The places in a half repeat after four blocks, 256 such i.
    Q4_UNROLL
    for (int c = 0; c < TC; ++c) {
        const float * x = a.x + (int64_t) q4k_mm_col(a, t0 + c < a.T ? t0 + c : t0) * a.ldx;
        Q4_UNROLL
        for (int e = 0; e < 256 / NT; ++e) {
            const int     i  = tid + e * NT, g = (i >> 6) & 3, q = 2 * (i & 3);
            const float * xi = x + 4 * i;
            float *       to = xs + c * n + 16 * (i >> 2);
            const int     p0 = q4x_wide_pair(q, g), p1 = q4x_wide_pair(q + 1, g);
            for (int k = 0; k < nb; ++k) {
                const float4 v = q4x_rd16(xi + 1024 * k);
                *reinterpret_cast<float2 *>(to + 1024 * k + p0) = make_float2(v.x, v.y);
                *reinterpret_cast<float2 *>(to + 1024 * k + p1) = make_float2(v.z, v.w);
            }
        }
    }
    q4_sync(it);

    const float * xb[2] = {xs + 256 * gi + 16 * half + 4 * q4x_wide_word(2 * part, gi),
                           xs + 256 * gi + 16 * half + 4 * q4x_wide_word(2 * part + 1, gi)};
    const int     shift = 16 * (gi & 1) + 8 * half;  // to this half's scales, from a 4-byte boundary
    float         acc[TC][2][4];
    Q4_UNROLL
    for (int z = 0; z < TC; ++z) {
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            acc[z][0][i] = acc[z][1][i] = 0.0f;
        }
    }
    for (int k = 0; k < nb; ++k) {
        uint32_t v[6][2], t[5];
        Q4_UNROLL
        for (int m = 0; m < 6; ++m) {
            v[m][0] = q4x_pick(b.next[m].v[0], b.w[m].v[0], from0);
            v[m][1] = q4x_pick(b.next[m].v[1], b.w[m].v[1], from1);
        }
        Q4_UNROLL
        for (int i = 0; i < 5; ++i) {
            const int j = i + 1;
            t[i]        = gi >= 2 ? b.tail[j >> 1].v[j & 1] : b.tail[i >> 1].v[i & 1];
        }
        if (k + 1 < nb) {  // the next block's bytes are on their way while this one is computed
            words += 840;
            tail += 840;
            q4x_q6k_load(words, tail, wraps, b);
        }
        const float d = q4_f16_to_f32((uint16_t) ((t[4] >> (16 * (gi & 1))) & 0xffffu));
        float       u[TC][2][4];
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {  // values 128 h .. 128 h + 127 of the block
            q4x_q6k_scale c[4];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t w = q4x_funnel(t[2 * h + (j >> 1)], t[2 * h + (j >> 1) + 1], shift);
                const float    s = (float) (int) (int8_t) ((w >> (16 * (j & 1))) & 0xffu);
                c[j].s           = s;
                c[j].lo          = s * (j < 3 ? 32800.0f : 2097184.0f);  // 2^15 + 32, 2^21 + 32
                c[j].hi          = s * (j < 3 ? 160.0f : 8224.0f);       // 2^7 + 32, 2^13 + 32
            }
            Q4_UNROLL
            for (int w = 0; w < 2; ++w) {
                const uint32_t l0 = v[2 * h][w], l1 = v[2 * h + 1][w], q = v[4 + h][w];
                float          f[4][4];
                q4x_q6k_low(q4x_pick(l0, q << 4, 0x0f0f0f0fu), c[0], f[0]);
                q4x_q6k_low(q4x_pick(l1, q << 2, 0x0f0f0f0fu), c[1], f[1]);
                q4x_q6k_low(q4x_pick(l0 >> 4, q, 0x0f0f0f0fu), c[2], f[2]);
                q4x_q6k_high(q4x_pick(l1 >> 2, q, 0x3c3c3c3cu), c[3], f[3]);
                Q4_UNROLL
                for (int z = 0; z < TC; ++z) {
                    const float * xw   = xb[w] + z * n + 128 * h;
                    float         y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const q4f_w4 in = q4f_ld16(xw + 32 * j);
                        Q4_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            y[i] = q4_fma(f[j][i], q4_as_f32(in.v[i]), y[i]);
                        }
                    }
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        if (h == 0) {
                            u[z][w][i] = y[i];
                        } else {
                            acc[z][w][i] = q4_fma(d, u[z][w][i] + y[i], acc[z][w][i]);
                        }
                    }
                }
            }
        }
        xb[0] += 1024;
        xb[1] += 1024;
    }

    // q4_sum16 over the half's slots: 8 apart are the two parts, then 4, 2 and 1 within a part
    Q4_UNROLL
    for (int z = 0; z < TC; ++z) {
        float s[4];
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const float s0 = acc[z][0][i] + q4_shfl_xor(it, acc[z][0][i], 1);
            const float s1 = acc[z][1][i] + q4_shfl_xor(it, acc[z][1][i], 1);
            s[i]           = s0 + s1;
        }
        if (part == 0) {
            red[z * (NT / 2) + (tid >> 1)] = (s[0] + s[2]) + (s[1] + s[3]);
        }
    }
    q4_sync(it);
    Q4_UNROLL
    for (int z = 0; z < TC; ++z) {
        if ((tid & 15) == 0 && t0 + z < a.T) {  // a row's eight halves in order
            const float * s = red + z * (NT / 2) + 8 * rho;
            float         y = s[0];
            Q4_UNROLL
            for (int i = 1; i < 8; ++i) {
                y = y + s[i];
            }
            q4k_mm_store<q4::T_Q6_K>(a, r, t0 + z, y);
        }
    }
}

// ---- Q5_K

constexpr int q4x_q5k_nt   = 256;
constexpr int q4x_q5k_rows = q4x_q5k_nt / 16;
constexpr int q4x_q5k_n    = 2048;  // values a row

// What a thread reads of a block for its 32 values: the factors and scales, their bits 4 and their bits 0 .. 3.
struct q4x_q5k_words {
    q4x_w4 head, high[2], low[2];
};
Q4_DEV void q4x_q5k_load(const uint8_t * p, int ib, q4x_q5k_words & b) {
    b.head = q4x_rd16u(p);
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        b.high[i] = q4x_rd16u(p + 16 + 16 * i);
        b.low[i]  = q4x_rd16u(p + 48 + 32 * (ib >> 1) + 16 * i);
    }
}

template <int NT, int TC>
Q4_DEV void q4k_gemvx_q5k_wide(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == q4x_q5k_nt && (TC == 1 || TC == 2), "q4k_gemvx_q5k_wide: NT is 256, one or two columns");
    constexpr int   K = q4x_q5k_n;
    const int       tid = it.tid(), lane = tid & 15, ib = lane & 7;
    const int       r  = it.bx() * q4x_q5k_rows + (tid >> 4);
    const uint8_t * p  = a.w.data + (uint64_t) r * a.w.row_bytes + 176 * (lane >> 3);
    q4x_q5k_words   b;
    q4x_q5k_load(p, ib, b);  // on its way while the inputs are staged

    // values 4 i .. 4 i + 3; a run of eight such places is turned by its number, so that the threads of a sub-group
    // read different banks
    float * const xs = reinterpret_cast<float *>(lds);
    const int     t0 = it.by() * TC;
    for (int i = tid; i < K / 4; i += NT) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int c = t0 + t < a.T ? t0 + t : t0;
            *reinterpret_cast<float4 *>(xs + t * K + 4 * (i ^ ((i >> 3) & 7))) =
                q4x_rd16(a.x + (int64_t) q4k_mm_col(a, c) * a.ldx + 4 * i);
        }
    }
    q4_sync(it);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int seg = lane; seg < K / 32; seg += 16) {
        const q4x_q5k_words c = b;
        if (seg + 16 < K / 32) {
            p += 2 * 176;
            q4x_q5k_load(p, ib, b);
        }
        // q4d_k4_scale_min on the 12 bytes after the factors
        const int      s8 = 8 * (ib & 3);
        const uint32_t w0 = c.head.v[1] >> s8, w1 = c.head.v[2] >> s8, w2 = c.head.v[3] >> s8;
        const int      sc = (int) (ib < 4 ? w0 & 63u : (w2 & 15u) | ((w0 >> 2) & 48u));
        const int      mn = (int) (ib < 4 ? w1 & 63u : ((w2 >> 4) & 15u) | ((w1 >> 2) & 48u));
        const float    scale  = q4_f16_to_f32((uint16_t) (c.head.v[0] & 0xffffu)) * (float) sc;
        const float    offset = q4_f16_to_f32((uint16_t) (c.head.v[0] >> 16)) * (float) mn;
        float          dot[TC][4];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            dot[t][0] = dot[t][1] = dot[t][2] = dot[t][3] = 0.0f;
        }
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            // bit ib of every byte of the high bits goes to its bit 4; what is above that is the neighbours'
            const uint32_t h = c.high[j >> 2].v[j & 3];
            const uint32_t q = q4x_pick(c.low[j >> 2].v[j & 3] >> (4 * (ib & 1)), q4x_funnel(h, h, (ib + 28) & 31),
                                        0x0f0f0f0fu) & 0x1f1f1f1fu;
            const float    w[4] = {q4_fma((float) (uint8_t) q, scale, -offset),
                                   q4_fma((float) (uint8_t) (q >> 8), scale, -offset),
                                   q4_fma((float) (uint8_t) (q >> 16), scale, -offset),
                                   q4_fma((float) (uint8_t) (q >> 24), scale, -offset)};
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const q4f_w4 x = q4f_ld16(xs + t * K + 4 * (seg * 8 + (j ^ (seg & 7))));
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    dot[t][i] = q4_fma(w[i], q4_as_f32(x.v[i]), dot[t][i]);
                }
            }
        }
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = (acc[t] + (dot[t][0] + dot[t][1])) + (dot[t][2] + dot[t][3]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float y = q4_sum16(it, acc[t]);
        if (lane == 0 && t0 + t < a.T) {
            q4k_mm_store<q4::T_Q5_K>(a, r, t0 + t, y);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side (gpu/q4g_gemvx.cu)

// A launch q4k_gemvx_q5k_wide can take: whole tiles of 16 rows, one weight and inputs on 16-byte boundaries. The caller
// makes sure that a row would be one group of 16 lanes.
inline bool q4x_q5k_wide_takes(const q4a_mm & a) {
    return a.w.type == q4::T_Q5_K && a.w.n_in == q4x_q5k_n && a.w.n_out % q4x_q5k_rows == 0 && a.w.experts == nullptr &&
           a.w.data != nullptr && ((uintptr_t) a.w.data & 15u) == 0u && ((uintptr_t) a.x & 15u) == 0u && a.ldx % 4 == 0;
}

inline size_t q4x_wide_lds(const q4a_mm & a, int cols = 1) {
    return (size_t) (cols * (a.w.n_in + 8 * (cols == 1 ? q4x_wide_nt : q4x_wide_nt2) / 16)) * sizeof(float);
}
// How many columns of such a launch one work-group takes: two where they fit in group-local memory (48 KB on Pascal).
inline int q4x_wide_cols(const q4a_mm & a) {
    return a.T > 1 && a.w.n_in <= 4096 && a.w.n_out % (q4x_wide_nt2 / 16) == 0 ? 2 : 1;
}

// A launch this kernel can take: Q6_K rows of up to 8192 values in whole sets of four blocks, whole tiles of 8 rows,
// one weight on an 8-byte boundary, inputs on a 16-byte one. The caller makes sure that q4k_gemvx_q6k_t1 would run it
// with four groups a row.
inline bool q4x_wide_takes(const q4a_mm & a) {
    return a.w.type == q4::T_Q6_K && a.w.n_in <= 8192 && a.w.n_in % 1024 == 0 && a.w.n_out % q4x_wide_rows == 0 &&
           a.w.experts == nullptr && a.w.data != nullptr && ((uintptr_t) a.w.data & 7u) == 0u &&
           ((uintptr_t) a.x & 15u) == 0u && a.ldx % 4 == 0;
}
