// Project Maya - qwen4moe
//
// gpu/q4k_hc_wide.h - the hyper-connection stream mixer for prompts: q4k_hc_up_mix (gpu/q4k_hc.h), bit for bit, for
// four streams and a low rank of 256, eight tokens at a time and with the 8-byte loads of gpu/q4k_gemm_wide.h.
//
//   q4k_hc_up_mix_wide<NT, TYPE>   grid (n_embd / 32, ceil(T / 8)), NT = 128: 32 output elements of 8 tokens
//
// Why: the mixer by tiles (gpu/q4k_hc_tile.h) gives a thread one of the 16 lanes. The lanes of every gate are then
// added with four exchanges, which for the 16 products of a lane is half as much work again, and one thread of 16 has
// the result. Here eight threads have an output element. A thread computes two lanes, l and l + 8, which are the two
// that q4_sum16 adds first, for all eight tokens. Then the tokens are dealt out: threads that are to add their sums
// keep half of the tokens each and send the others', so that the next exchange has half as many, and after three of
// them each thread has the gate of one token, computes its sigmoid and adds the streams.
//
// Same bits: with 256 values the canonical order (GPU_DESIGN.md 5.3) gives each of the 16 lanes one segment of 16. The
// decoded values are q4k_gemm_wide's, which are the canonical ones; the chain over a lane's values, the tree of
// q4_sum16 (which of two sums is added to the other makes no difference), the sigmoid, and the streams added in order
// 0 .. 3 are those of q4k_hc_up_mix. tests/qwen4moe/gpu/test_hc.cpp (mix_wide) holds it to the CPU twin.

#pragma once

#include "q4k_gemm_wide.h"
#include "q4k_hc.h"

#include <cstdint>

constexpr int q4h_nt     = 128;  // 16 elements of 8 threads
constexpr int q4h_each   = q4h_nt / 8;
constexpr int q4h_sets   = 2;    // ... one set after the other, for one staging of the inputs
constexpr int q4h_block  = q4h_each * q4h_sets;
constexpr int q4h_rank   = 256;
constexpr int q4h_hc     = 4;
constexpr size_t q4h_lds = (size_t) q4h_rank * q4m_cols * sizeof(float);

#define Q4H_TYPES(X) X(Q4_K) X(Q6_K) X(Q8_0) X(BF16)

// A lane's 16 values of a gate row, eight at a time (see q4m_segment).
template <uint32_t TYPE> struct q4h_lane;

template <> struct q4h_lane<q4::T_Q4_K> : q4m_segment<q4::T_Q4_K> {
    const uint8_t * at;  // the lane's 16 codes

    Q4_DEV void begin(const uint8_t * row, int lane, const place &) {
        const int s = lane >> 1;
        q4m_k4_factors(row, s, dl, ml);
        ns = 4 * (s & 1);
        at = row + 16 + 32 * (s >> 1) + 16 * (lane & 1);
        w  = q4x_rd8(at);
    }
    Q4_DEV void take(const uint8_t *, int oct, const place &) {
        codes();
        if (oct == 0) {
            w = q4x_rd8(at + 8);
        }
    }
};

template <> struct q4h_lane<q4::T_Q6_K> : q4m_segment<q4::T_Q6_K> {
    struct place {
        q4m_place l, h;
        Q4_DEV void set(const uint8_t * row, int lane) {
            const int half = lane >> 3, qq = (lane >> 1) & 3, at = 16 * (lane & 1);
            l.set(row, 64 * half + 32 * (qq & 1) + at, 4 * (qq >> 1));
            h.set(row, 128 + 32 * half + at, 2 * qq - 4);
        }
    };
    Q4_DEV void begin(const uint8_t * row, int lane, const place & p) {
        const uint16_t * b  = reinterpret_cast<const uint16_t *>(row);
        const uint32_t   sc = (uint32_t) b[96 + (lane >> 1)] >> (8 * (lane & 1));
        s                   = q4_f16_to_f32(b[104]) * (float) (int) (int8_t) (sc & 0xffu);
        off                 = 160.0f * s;
        l.open(row, p.l);
        h.open(row, p.h);
    }
    Q4_DEV void take(const uint8_t * row, int oct, const place & p) {
        uint32_t a[2], b[2];
        l.take(p.l, a);
        h.take(p.h, b);
        c[0] = q4x_pick(a[0], b[0], 0x0f0f0f0fu);
        c[1] = q4x_pick(a[1], b[1], 0x0f0f0f0fu);
        if (oct == 0) {
            l.next(row, p.l, 0, true);
            h.next(row, p.h, 0, true);
        }
    }
};

template <> struct q4h_lane<q4::T_Q8_0> : q4m_segment<q4::T_Q8_0> {
    struct place {
        q4m_place s;
        Q4_DEV void set(const uint8_t * row, int lane) { s.set(row, 34 * (lane >> 1) + 2 + 16 * (lane & 1), 0); }
    };
    Q4_DEV void begin(const uint8_t * row, int lane, const place & p) {
        d   = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(row + 34 * (lane >> 1)));
        off = 384.0f * d;
        s.open(row, p.s);
    }
    Q4_DEV void take(const uint8_t * row, int oct, const place & p) {
        s.take(p.s, c);
        if (oct == 0) {
            s.next(row, p.s, 0, !p.s.aligned());  // (a matrix may end with this block)
        }
    }
};

template <> struct q4h_lane<q4::T_BF16> : q4m_segment<q4::T_BF16> {
    Q4_DEV void begin(const uint8_t * row, int lane, const place &) {
        w[0] = q4x_rd8(row + 32 * lane);
        w[1] = q4x_rd8(row + 32 * lane + 8);
        c[0] = q4x_rd8(row + 32 * lane + 16);
        c[1] = q4x_rd8(row + 32 * lane + 24);
    }
    Q4_DEV void take(const uint8_t *, int, const place &) {  // (the first eight, then the others)
        const q4x_w2 a = w[0], b = w[1];
        w[0] = c[0], w[1] = c[1];
        c[0] = a, c[1] = b;
    }
};

// Thread j of 8 has, for every token c, the sum v[c] of its lanes; it gets the sum over the threads for token j, added
// in the order of q4_sum16. Called by all threads.
Q4_DEV float q4h_deal(const q4_item & it, int j, const float (&v)[8]) {
    float     a[4], b[2];
    const int hi = j & 4, mid = j & 2, lo = j & 1;
    Q4_UNROLL
    for (int c = 0; c < 4; ++c) {
        a[c] = (hi != 0 ? v[c + 4] : v[c]) + q4_shfl_xor(it, hi != 0 ? v[c] : v[c + 4], 4);
    }
    Q4_UNROLL
    for (int c = 0; c < 2; ++c) {
        b[c] = (mid != 0 ? a[c + 2] : a[c]) + q4_shfl_xor(it, mid != 0 ? a[c] : a[c + 2], 2);
    }
    return (lo != 0 ? b[1] : b[0]) + q4_shfl_xor(it, lo != 0 ? b[0] : b[1], 1);
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hc_up_mix_wide(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == q4h_nt, "q4k_hc_up_mix_wide: NT is 128 (16 output elements of 8 threads)");
    using W        = q4h_lane<TYPE>;
    const int tid  = it.tid(), j = tid & 7, t0 = it.by() * q4m_cols;
    q4f_w4 *  xs   = reinterpret_cast<q4f_w4 *>(lds);
    // the low-rank rows, [16 values][2 halves of the tokens][16 lanes] of 16 bytes: a thread has four values of a lane
    // for four tokens (a token past the end is the first of the work-group: not stored)
    {
        const int           l = tid & 15, kq = (tid >> 4) & 3, half = tid >> 6;
        const float * const x = a.lo + 16 * l + 4 * kq;
        q4f_w4 * const      to = xs + (8 * kq + half) * 16 + l;
        float4              v[4];
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            const int t = t0 + 4 * half + c;
            v[c]        = q4x_rd16(x + (int64_t) (t < a.T ? t : t0) * a.ldl);
        }
        q4f_st16(to, {{q4_as_u32(v[0].x), q4_as_u32(v[1].x), q4_as_u32(v[2].x), q4_as_u32(v[3].x)}});
        q4f_st16(to + 32, {{q4_as_u32(v[0].y), q4_as_u32(v[1].y), q4_as_u32(v[2].y), q4_as_u32(v[3].y)}});
        q4f_st16(to + 64, {{q4_as_u32(v[0].z), q4_as_u32(v[1].z), q4_as_u32(v[2].z), q4_as_u32(v[3].z)}});
        q4f_st16(to + 96, {{q4_as_u32(v[0].w), q4_as_u32(v[1].w), q4_as_u32(v[2].w), q4_as_u32(v[3].w)}});
    }
    q4_sync(it);
    const int       t    = t0 + j < a.T ? t0 + j : t0;  // this thread's token
    int             e    = it.bx() * q4h_block + (tid >> 3);
    const uint8_t * row  = a.w_up.data + (uint64_t) e * a.w_up.row_bytes;
    const uint64_t  step = (uint64_t) a.n_embd * a.w_up.row_bytes;  // from a stream to the next
    // the bytes of a lane lie the same way in the rows of all streams and sets, which are whole words apart
    typename W::place p[2];
    p[0].set(row, j);
    p[1].set(row, j + 8);
    for (int set = 0; set < q4h_sets; ++set) {
        float sum = 0.0f;
        for (int pair = 0; pair < q4h_hc; pair += 2) {  // two streams at a time
            const uint8_t * const r[2] = {row + (uint64_t) pair * step, row + (uint64_t) (pair + 1) * step};
            float                 acc[2][q4m_cols] = {};
            Q4_UNROLL
            for (int z = 0; z < 2; ++z) {  // lane j, then lane j + 8
                W     w[2];
                float v[2][q4m_cols];
                Q4_UNROLL
                for (int i = 0; i < 2; ++i) {
                    w[i].begin(r[i], j + 8 * z, p[z]);
                    Q4_UNROLL
                    for (int c = 0; c < q4m_cols; ++c) {
                        v[i][c] = 0.0f;
                    }
                }
                const q4f_w4 * xk = xs + j + 8 * z;
                for (int oct = 0; oct < 2; ++oct) {
                    Q4_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        w[i].take(r[i], oct, p[z]);
                    }
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        const q4f_w4 xa = q4f_ld16(xk + 32 * k), xb = q4f_ld16(xk + 32 * k + 16);
                        Q4_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const float u = w[i].value(k);
                            Q4_UNROLL
                            for (int c = 0; c < 4; ++c) {
                                v[i][c]     = q4_fma(u, q4_as_f32(xa.v[c]), v[i][c]);
                                v[i][4 + c] = q4_fma(u, q4_as_f32(xb.v[c]), v[i][4 + c]);
                            }
                        }
                    }
                    xk += 256;
                }
                Q4_UNROLL
                for (int i = 0; i < 2; ++i) {
                    Q4_UNROLL
                    for (int c = 0; c < q4m_cols; ++c) {
                        acc[i][c] = z == 0 ? v[i][c] : acc[i][c] + v[i][c];
                    }
                }
            }
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const float gate = q4h_deal(it, j, acc[i]);
                const float x    = a.xn[(int64_t) t * a.ldx + (int64_t) (pair + i) * a.n_embd + e];
                sum              = sum + x * q4x_sigmoid(gate * a.w_up.scale);
            }
        }
        if (t0 + j < a.T) {
            a.mixed[(int64_t) t * a.ldm + e] = sum * (1.0f / (float) q4h_hc);
        }
        e += q4h_each;
        row += (uint64_t) q4h_each * a.w_up.row_bytes;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher (gpu/q4g_gemm_wide.cu: CUDA, HIP and the emulation), with q4g_hc_up_mix's argument

#if !defined(Q4_GPU_SYCL)
// four streams of rank 256 and whole work-groups of elements; the weight, its streams and every sixteenth of its rows
// 8-byte aligned (a Q6_K row has 210 bytes), the low-rank rows 16-byte
inline bool q4g_hc_up_mix_wide_supported(const q4a_hc_mix & a) {
    bool type = false;
#define Q4H_IS(T) type = type || a.w_up.type == q4::T_##T;
    Q4H_TYPES(Q4H_IS)
#undef Q4H_IS
    return type && a.hc == q4h_hc && a.w_up.n_in == q4h_rank && a.T >= 1 && a.n_embd > 0 &&
           a.n_embd % q4h_block == 0 && a.w_up.data != nullptr && ((uintptr_t) a.w_up.data & 7u) == 0u &&
           (a.w_up.row_bytes * (uint64_t) q4h_each) % 8u == 0u && ((uintptr_t) a.lo & 15u) == 0u && a.ldl % 4 == 0;
}
void q4g_hc_up_mix_wide(q4g_stream_t s, const q4a_hc_mix & a);  // (checked by q4g_gemm_wide_check)
#endif
