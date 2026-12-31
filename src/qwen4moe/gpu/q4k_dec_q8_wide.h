// Project Maya - qwen4moe
//
// gpu/q4k_dec_q8_wide.h - the decode GEMV of a Q8_0 weight with 8-byte loads and the inputs in group-local memory: the
// bits of q4k_dec_q8_0<8, TC> (gpu/q4k_dec_mm.h).
//
//   q4k_dec_q8_0_wide<NT, STEPS>   grid (T, work-groups), NT = 256: `per` rows of 1024 STEPS values and one column, 16
//                                  rows at a time. The columns of the same rows are neighbours in the grid, so they run
//                                  at the same time and the card's cache has the weights for all after the first
//
// Why: q4k_dec_q8_0 gives every row a work-group of its own, which loads all inputs from global memory again (32 KB
// beside the 8.7 KB of a row of 8192 weights), and the weights two bytes at a time, with a conversion for each of them.
// A GTX 1050 reads the weights at 33 GB/s that way, where its memory gives 104. Here the rows are shared evenly among
// two work-groups a multiprocessor, each with one copy of the inputs, and a thread loads 8 bytes at a time.
//
// Which bytes, and why the bits stay the same
//   - q4k_dec_q8_0 has 256 chains a row, one for each block 0 .. 31 and each four values of it: a chain takes its
//     block, then the block 32 further on, and so on, acc = fma(d, s, acc) with s the four products added in order.
//     The chains here are the same, in the same order.
//   - q4_sum16 adds the chains of two neighbouring blocks. A thread takes both, 16 chains, so it adds them itself, in
//     the same tree. Only the 16 sums of a row go through group-local memory, to be added in their order.
//   - Two blocks are 68 bytes. An even thread's start at a multiple of 8, an odd one's 4 bytes after one: nine 8-byte
//     words hold them. Once the odd threads have moved on by half a word, every code has a fixed place.
//   - A code q is an int8. With its top bit turned it is q + 128, and under the exponent of 2^23 or 2^15 the float
//     2^23 + 128 + q or 2^15 + 128 + q: one operation on bits and one subtraction, both exact, and no conversion
//     (Pascal converts at a quarter of its rate for additions).
//
// STEPS is a template parameter to keep the code short. In a decode step dozens of kernels run between two calls of
// this one, so its instructions come from global memory again each time: 3 us of a call's 28 on a GTX 1050, and 6 when
// the kernel took rows of any length.
// tests/qwen4moe/gpu/test_dec_q8_wide.cpp holds it to q4k_dec_q8_0.

#pragma once

#include "q4k_dec_mm.h"
#include "q4k_gemvx_wide.h"  // q4x_rd8, q4x_rd16

#include <cstdint>

constexpr int q4d_wide_nt   = 256;
constexpr int q4d_wide_team = q4d_wide_nt / 16;  // the rows a work-group computes at a time, 16 threads each
constexpr int q4d_wide_most = 128;               // the rows it takes at most (their sums need 64 bytes each)

Q4_DEV uint32_t q4x_mask_xor(uint32_t a, uint32_t mask, uint32_t bits) {  // (a & mask) ^ bits, one instruction
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(a), "r"(mask), "r"(bits));
    return r;
#else
    return (a & mask) ^ bits;
#endif
}

// the int8 codes at bits 0 .. 7 and 8 .. 15 of a word
Q4_DEV float q4d_i8_first(uint32_t t) {
    return q4_as_f32(q4x_mask_xor(t, 0x000000ffu, 0x4b000080u)) - 8388736.0f;  // 2^23 + 128
}
Q4_DEV float q4d_i8_second(uint32_t t) {
    return q4_as_f32(q4x_mask_xor(t, 0x0000ff00u, 0x47008000u)) - 32896.0f;  // 2^15 + 128
}

// the nine 8-byte words with a thread's two blocks
struct q4d_q8_words {
    uint32_t v[18];
};
Q4_DEV void q4d_q8_load(const uint8_t * p, q4d_q8_words & w) {
    Q4_UNROLL
    for (int i = 0; i < 9; ++i) {
        const q4x_w2 u = q4x_rd8(p + 8 * i);
        w.v[2 * i]     = u.v[0];
        w.v[2 * i + 1] = u.v[1];
    }
}

template <int NT, int STEPS>
Q4_DEV void q4k_dec_q8_0_wide(const q4_item & it, unsigned char * lds, const q4a_mm & a, int per) {
    static_assert(NT == q4d_wide_nt, "q4k_dec_q8_0_wide: NT is 256 (16 rows of 16 threads)");
    static_assert(STEPS >= 1 && STEPS <= 8, "q4k_dec_q8_0_wide: rows of 1024 to 8192 values");
    constexpr uint32_t rb  = 1088 * STEPS;  // the bytes of a row
    const int          tid = it.tid(), part = tid & 15, team = tid >> 4;
    const bool         odd = (part & 1) != 0;
    float *            xs  = reinterpret_cast<float *>(lds);
    float *            red = xs + 1024 * STEPS;  // [per][16]

    // The inputs, 16 bytes a place. Values 4 c .. 4 c + 3 of the two blocks of thread `part` (c < 16) lie at place
    // 8 c + part % 8 of its half of the step, so that eight neighbouring threads read eight neighbouring places. All
    // loads are on their way, the first step's weights too, before the first one is waited for.
    const float * x = a.x + (int64_t) it.bx() * a.ldx + 4 * ((tid & 128) | ((tid & 7) << 4) | ((tid >> 3) & 15));
    float4        v[STEPS];
    Q4_UNROLL
    for (int k = 0; k < STEPS; ++k) {
        v[k] = q4x_rd16(x + 1024 * k);
    }
    const int       first = it.by() * per, left = a.w.n_out - first, rows = left < per ? left : per;
    const uint8_t * p     = a.w.data + (uint64_t) (uint32_t) (first + team) * rb + (68 * part - (odd ? 4 : 0));
    q4d_q8_words    w;
    if (team < rows) {
        q4d_q8_load(p, w);
    }
    Q4_UNROLL
    for (int k = 0; k < STEPS; ++k) {
        reinterpret_cast<float4 *>(xs)[tid + NT * k] = v[k];
    }
    q4_sync(it);

    for (int r = team; r < rows; r += q4d_wide_team) {
        float acc[2][8];
        Q4_UNROLL
        for (int c = 0; c < 16; ++c) {
            acc[c >> 3][c & 7] = 0.0f;
        }
        const float * xk = xs + 4 * (128 * (part >> 3) + (part & 7));
        for (int k = 0; k < STEPS; ++k) {
            uint32_t b[17];  // block 0's factor and codes from bit 0 on, block 1's from bit 16 of b[8]
            Q4_UNROLL
            for (int i = 0; i < 17; ++i) {
                b[i] = odd ? w.v[i + 1] : w.v[i];
            }
            // the next step's bytes are on their way while this one's are computed: after the last, the next row's
            if (k + 1 < STEPS || r + q4d_wide_team < rows) {
                p += k + 1 < STEPS ? 1088u : q4d_wide_team * rb - 1088u * (STEPS - 1);
                q4d_q8_load(p, w);
            }
            Q4_UNROLL
            for (int e = 0; e < 2; ++e) {
                const float d = q4_f16_to_f32((uint16_t) ((e == 0 ? b[0] : b[8] >> 16) & 0xffffu));
                Q4_UNROLL
                for (int c = 0; c < 8; ++c) {
                    const uint32_t q01 = e == 0 ? b[c] >> 16 : b[9 + c], q23 = e == 0 ? b[c + 1] : b[9 + c] >> 16;
                    const q4f_w4   u   = q4f_ld16(xk + 32 * (8 * e + c));
                    float          s   = q4d_i8_first(q01) * q4_as_f32(u.v[0]);
                    s                  = q4_fma(q4d_i8_second(q01), q4_as_f32(u.v[1]), s);
                    s                  = q4_fma(q4d_i8_first(q23), q4_as_f32(u.v[2]), s);
                    s                  = q4_fma(q4d_i8_second(q23), q4_as_f32(u.v[3]), s);
                    acc[e][c]          = q4_fma(d, s, acc[e][c]);
                }
            }
            xk += 1024;
        }
        // q4_sum16: 8 apart are the two blocks, then 4, 2 and 1 within a block
        float u[8];
        Q4_UNROLL
        for (int c = 0; c < 8; ++c) {
            u[c] = acc[0][c] + acc[1][c];
        }
        red[16 * r + part] = ((u[0] + u[4]) + (u[2] + u[6])) + ((u[1] + u[5]) + (u[3] + u[7]));
    }
    q4_sync(it);
    if (tid < rows) {  // a row's 16 sums in order
        const float * s = red + 16 * tid;
        float         y = s[0];
        Q4_UNROLL
        for (int i = 1; i < 16; ++i) {
            y = y + s[i];
        }
        q4k_mm_store<q4::T_Q8_0>(a, first + tid, it.bx(), y);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side (gpu/q4g_dec_mm.cu)

// the rows of a work-group when n_out rows are shared among `groups` of them
inline int q4d_wide_rows(int n_out, int groups) {
    const int per = (n_out + groups - 1) / groups;
    return per < q4d_wide_most ? per : q4d_wide_most;
}
inline size_t q4d_wide_lds(const q4a_mm & a, int per) {
    return (size_t) (a.w.n_in + 16 * per) * sizeof(float);
}

// A launch this kernel can take: Q8_0 rows of 1024, 2048, 4096 or 8192 values, one weight on an 8-byte boundary, inputs
// on a 16-byte one, columns as they lie.
inline bool q4d_wide_takes(const q4a_mm & a) {
    const int n = a.w.n_in;
    return a.w.type == q4::T_Q8_0 && (n == 1024 || n == 2048 || n == 4096 || n == 8192) &&
           a.w.experts == nullptr && a.w.data != nullptr && ((uintptr_t) a.w.data & 7u) == 0u && a.cols == nullptr &&
           ((uintptr_t) a.x & 15u) == 0u && a.ldx % 4 == 0;
}
