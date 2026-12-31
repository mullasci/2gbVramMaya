// Project Maya - qwen4moe
//
// gpu/q4k_hc_few.h - the hyper-connection stream mixer for one token or two: q4k_hc_up_mix (gpu/q4k_hc.h), bit for
// bit, for four streams, a low rank of 256 and a Q6_K weight, with 8-byte loads.
//
//   q4k_hc_up_mix_few<NT, TC>   grid (work-groups, ceil(T / TC)), NT = 256: `per` output elements of TC tokens, 32
//                               elements at a time
//
// Why: the mixer by tiles (gpu/q4k_hc_tile.h) copies the weights to group-local memory, reads them from there 16 bits
// at a time and adds the 16 lanes of every gate with four exchanges. A GTX 1050 reads the weights at 32 GB/s that way,
// where its memory gives 104. Here eight threads have an output element, two for the gate of each of the four streams.
// A thread decodes eight lanes from the words it has loaded itself; one exchange completes a gate, and three add the
// streams. The elements are shared evenly among two work-groups a multiprocessor, each with one copy of the low-rank
// rows.
//
// Which bytes, and why the bits stay the same
//   - With 256 values the canonical order (GPU_DESIGN.md 5.3) gives each of the 16 lanes one segment of 16. A gate row
//     is one block of 210 bytes: 32 bytes hold the low bits of four lanes, 32 bytes the high bits of eight. A thread
//     has the lanes of one parity, 16 bytes in each of these runs. The block of element e starts 2 (e % 4) bytes past
//     an 8-byte boundary, so it loads three words and shifts them into place.
//   - A code u under the exponent of 2^7 is the float 128 + u, and factor * (128 + u) - factor * 160 in one fused
//     operation is factor * (u - 32), the decoder's value: nothing is rounded (the products have at most 21 and 24
//     bits).
//   - The chain over a lane's values, the tree of q4_sum16 (8 apart are the two halves of a block, 4 and 2 lie within
//     a thread, 1 is the exchange), the sigmoid, and the streams added in order 0 .. 3 are those of q4k_hc_up_mix.
//
// The halves of a block are a loop, not written out, to keep the code short: in a decode step it comes from global
// memory again at every call (see gpu/q4k_dec_q8_wide.h).
// tests/qwen4moe/gpu/test_hc.cpp (mix_few) holds it to the CPU twin.

#pragma once

#include "q4k_gemvx_wide.h"  // q4x_rd8, q4x_pick, q4x_funnel, q4x_mask_or
#include "q4k_hc.h"

#include <cstdint>

constexpr int q4hf_nt   = 256;
constexpr int q4hf_each = q4hf_nt / 8;  // the output elements a work-group computes at a time
constexpr int q4hf_rank = 256;
constexpr int q4hf_hc   = 4;
constexpr int q4hf_rb   = 210;  // the bytes of a gate row

// What a thread loads for its lanes of half a block: 16 bytes at any even place of two runs of low bits and of one of
// high bits, and the 18 bytes with the scales and the factor.
struct q4hf_words {
    q4x_w2 run[3][3], tail[3];
};
Q4_DEV void q4hf_load(const uint8_t * p, int h, int odd, bool shifted, q4hf_words & w) {
    Q4_UNROLL
    for (int m = 0; m < 3; ++m) {
        const uint8_t * q = p + (m < 2 ? 64 * h + 32 * m : 128 + 32 * h) + 16 * odd;
        w.run[m][0]       = q4x_rd8(q);
        w.run[m][1]       = q4x_rd8(q + 8);
        w.run[m][2]       = {{0u, 0u}};
        if (shifted) {
            w.run[m][2] = q4x_rd8(q + 16);
        }
    }
    Q4_UNROLL
    for (int i = 0; i < 3; ++i) {
        w.tail[i] = q4x_rd8(p + 192 + 8 * i);
    }
}

// the N 4-byte words from byte `off` (0, 2, 4 or 6) of three 8-byte ones on
template <int N> Q4_DEV void q4hf_align(const q4x_w2 (&w)[3], int off, uint32_t (&t)[N]) {
    uint32_t u[N + 1];
    Q4_UNROLL
    for (int i = 0; i <= N; ++i) {
        const uint32_t a = w[i >> 1].v[i & 1], b = i < 5 ? w[(i + 1) >> 1].v[(i + 1) & 1] : 0u;
        u[i]             = off >= 4 ? b : a;
    }
    Q4_UNROLL
    for (int i = 0; i < N; ++i) {
        t[i] = q4x_funnel(u[i], u[i + 1], 8 * (off & 2));
    }
}

// the value of the code at bits 16 .. 21 of t (the others are ignored); below = 160 * factor
Q4_DEV float q4hf_value(uint32_t t, float factor, float below) {
    return q4_fma(q4_as_f32(q4x_mask_or(t, 0x003f0000u, 0x43000000u)), factor, -below);
}

template <int NT, int TC>
Q4_DEV void q4k_hc_up_mix_few(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a, int per) {
    static_assert(NT == q4hf_nt, "q4k_hc_up_mix_few: NT is 256 (32 output elements of 8 threads)");
    static_assert(TC == 1 || TC == 2, "q4k_hc_up_mix_few: one token or two");
    const int tid = it.tid(), odd = tid & 1, s = (tid >> 1) & 3, el = tid >> 3;
    const int first = it.bx() * per, left = a.n_embd - first, mine = left < per ? left : per;  // a multiple of 4
    const int t0 = it.by() * TC, off = 2 * (el & 3);
    q4f_w4 *  xs = reinterpret_cast<q4f_w4 *>(lds);  // the low-rank rows, [TC][64] of four values

    // The element of a turn, and 2 (e % 4) bytes before its gate row. A thread that has none left goes along with one
    // whose row lies the same way and stores nothing (rule R5: every lane exchanges).
    auto element = [&](int turn) { return first + (turn + el < mine ? turn + el : el & 3); };
    auto block   = [&](int e) { return a.w_up.data + (uint64_t) (uint32_t) (s * a.n_embd + e) * q4hf_rb - off; };
    const uint8_t * p = block(element(0));
    q4hf_words      w;
    q4hf_load(p, 0, odd, off != 0, w);  // on its way while the low-rank rows are staged
    if (tid < 64 * TC) {
        const int t = t0 + (tid >> 6);
        q4f_st16(xs + tid, q4f_ld16(a.lo + (int64_t) (t < a.T ? t : t0) * a.ldl + 4 * (tid & 63)));
    }
    q4_sync(it);

    const int z = TC == 1 ? 0 : odd, t = t0 + z < a.T ? t0 + z : t0;  // the token whose sigmoids this thread computes
    for (int turn = 0; turn < mine; turn += q4hf_each) {
        const int   e = element(turn);
        const float x = a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + e];
        float       acc[TC][4];
        Q4_UNROLL_N(1)
        for (int h = 0; h < 2; ++h) {  // values 128 h .. 128 h + 127
            const q4hf_words k = w;
            // the next half's bytes are on their way while this one is computed: after the second, the next element's
            if (h == 1) {
                p = block(element(turn + q4hf_each));
            }
            if (h == 0 || turn + q4hf_each < mine) {
                q4hf_load(p, 1 - h, odd, off != 0, w);
            }
            uint32_t low[2][4], high[4], tail[5];
            q4hf_align(k.run[0], off, low[0]);
            q4hf_align(k.run[1], off, low[1]);
            q4hf_align(k.run[2], off, high);
            q4hf_align(k.tail, off, tail);
            const float d = q4_f16_to_f32((uint16_t) (tail[4] & 0xffffu));
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {  // lane 8 h + 2 q + odd
                const uint32_t sc     = (h != 0 ? tail[2 + (q >> 1)] : tail[q >> 1]) >> (16 * (q & 1) + 8 * odd);
                const float    factor = d * (float) (int) (int8_t) (sc & 0xffu), below = 160.0f * factor;
                const q4f_w4 * xq = xs + 32 * h + 8 * q + 4 * odd;
                float          v[TC];
                Q4_UNROLL
                for (int c = 0; c < TC; ++c) {
                    v[c] = 0.0f;
                }
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const uint32_t l  = q < 2 ? low[q & 1][i] : low[q & 1][i] >> 4;
                    const uint32_t b  = q == 0 ? high[i] << 4 : q == 1 ? high[i] << 2 : q == 2 ? high[i] : high[i] >> 2;
                    const uint32_t u  = q4x_pick(l, b, 0x0f0f0f0fu);
                    const float    f[4] = {q4hf_value(u << 16, factor, below), q4hf_value(u << 8, factor, below),
                                           q4hf_value(u, factor, below), q4hf_value(u >> 8, factor, below)};
                    Q4_UNROLL
                    for (int c = 0; c < TC; ++c) {
                        const q4f_w4 in = q4f_ld16(xq + 64 * c + i);
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            v[c] = q4_fma(f[j], q4_as_f32(in.v[j]), v[c]);
                        }
                    }
                }
                Q4_UNROLL
                for (int c = 0; c < TC; ++c) {
                    acc[c][q] = h == 0 ? v[c] : acc[c][q] + v[c];
                }
            }
        }
        float half[TC];
        Q4_UNROLL
        for (int c = 0; c < TC; ++c) {
            half[c] = (acc[c][0] + acc[c][2]) + (acc[c][1] + acc[c][3]);
        }
        // of two tokens each of the two threads completes one
        const float gate = half[z] + q4_shfl_xor(it, TC == 1 ? half[0] : half[TC - 1 - z], 1);
        const float y0   = x * q4x_sigmoid(gate * a.w_up.scale);
        const float y1 = q4_shfl_xor(it, y0, 2), y2 = q4_shfl_xor(it, y0, 4), y3 = q4_shfl_xor(it, y0, 6);
        if (s == 0 && (TC == 2 || odd == 0) && turn + el < mine && t0 + z < a.T) {
            float sum = 0.0f + y0;
            sum       = sum + y1;
            sum       = sum + y2;
            sum       = sum + y3;
            a.mixed[(int64_t) t * a.ldm + e] = sum * (1.0f / (float) q4hf_hc);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher (gpu/q4g_hc.cu: CUDA, HIP and the emulation), with q4g_hc_up_mix's argument

#if !defined(Q4_GPU_SYCL)
// the elements of a work-group when `groups` of them share all: whole sets of the four ways a row can lie
inline int q4hf_per(int n_embd, int groups) {
    return ((n_embd + groups - 1) / groups + 3) / 4 * 4;
}
// four streams of rank 256 in Q6_K, a width of whole fours, the weight 8-byte and the low-rank rows 16-byte aligned
inline bool q4g_hc_up_mix_few_supported(const q4a_hc_mix & a) {
    return a.w_up.type == q4::T_Q6_K && a.w_up.row_bytes == (uint64_t) q4hf_rb && a.hc == q4hf_hc &&
           a.w_up.n_in == q4hf_rank && a.T >= 1 && a.n_embd > 0 && a.n_embd % 4 == 0 && a.w_up.data != nullptr &&
           ((uintptr_t) a.w_up.data & 7u) == 0u && ((uintptr_t) a.lo & 15u) == 0u && a.ldl % 4 == 0;
}
// `groups`: among how many work-groups the elements of two tokens are shared (two a multiprocessor)
void q4g_hc_up_mix_few(q4g_stream_t s, const q4a_hc_mix & a, int groups);  // (checked by q4g_hc_tile_check)
#endif
