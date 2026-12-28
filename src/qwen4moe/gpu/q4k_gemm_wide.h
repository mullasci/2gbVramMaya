// Project Maya - qwen4moe
//
// gpu/q4k_gemm_wide.h - the canonical GEMM for a prompt's dense products with 8-byte loads: the bits of
// q4k_gemm<256, TYPE> (gpu/q4k_gemm.h), for rows of whole rounds of 512 values.
//
//   q4k_gemm_wide<NT, TYPE>   grid (ceil(n_out / 24), ceil(T / 8)), NT = 128: 24 rows of 8 columns
//
// Why: q4k_gemm decodes every weight again for each four columns, with a load for every byte and a conversion for every
// value. A GTX 1050 computes 32 columns of a 2048 x 12288 matrix in 15 ms that way, a twentieth of what its units
// could do. Here a thread decodes a value once for eight columns, in three or four operations and without a conversion
// (Pascal converts at a quarter of its rate for additions), and it takes 2.4 ms.
//
// The shape is what was fastest there: small work-groups of which four or more share a multiprocessor, so that one
// works while another waits for its loads. That leaves a thread 128 registers or fewer, which three rows use up. The
// loops are written out for eight values and not for the 32 of a segment: that code does not fit the instruction cache.
//
// Which values, and why the bits stay the same
//   - The canonical order (GPU_DESIGN.md 5.3) gives lane l of 16 the segments l, l + 16, ... of 32 values, one chain
//     acc = fma(w, x, acc) over all of them, and adds the 16 chains with q4_sum16. A work-group is 8 such groups of
//     lanes with three rows each, and a round is one segment of every lane, as in q4k_gemm.
//   - A decoded weight is the canonical one (gpu/q4k_decode.h) to the bit. A code u of a packed word becomes the float
//     2^k + u by one operation on bits, and u by an exact subtraction. For Q6_K and Q8_0 the weight is an exact
//     product of a factor of at most 18 bits and a code of at most 8. For Q4_K and Q5_K it is dl * u - ml, whose
//     product is exact (17 bits and 5), so one fused operation rounds once, as the canonical subtraction does.
//   - The inputs of a round are staged in group-local memory, [32 values][2 halves of the columns][16 lanes] of 16
//     bytes: the 16 lanes read 16 neighbouring places.
// tests/qwen4moe/gpu/test_gemm.cpp (wide) holds it to q4k_gemm.

#pragma once

#include "q4k_dec_q8_wide.h"  // q4x_mask_xor
#include "q4k_gemm.h"
#include "q4k_gemvx_wide.h"  // q4x_rd8, q4x_rd16, q4x_mask_or, q4x_pick, q4x_funnel

#include <cstdint>

constexpr int q4m_nt    = 128;
constexpr int q4m_rows  = 3;                       // of a group of 16 lanes
constexpr int q4m_block = q4m_nt / 16 * q4m_rows;  // rows of a work-group
constexpr int q4m_cols  = 8;
constexpr int q4m_round = 512;                     // values of a row: 16 segments of 32

#define Q4M_TYPES(X) X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(BF16) X(F32)

// Eight bytes at a time from places that are only 2-byte aligned, or some bits beside a byte: the words around them are
// loaded once each. Registers are what this kernel is short of, and a value that has none costs a load and a store of
// memory every time. So where the bytes lie in their words is worked out once for a thread's rows, which are whole
// words apart; and no array is read at an index that is known only at run time, for which the compiler would keep
// everything beside it in memory as well.
struct q4m_place {
    int at;       // the first word, in bytes from the row's round on
    int odd, sh;  // where the bytes begin in it: at which 4-byte half, and at which bit of that

    Q4_DEV bool aligned() const { return odd == 0 && sh == 0; }
    Q4_DEV void set(const uint8_t * row, int byte, int bit) {  // -8 <= bit < 16
        const int lead = (int) (((uintptr_t) row + (uintptr_t) byte) & 7u), pos = 8 * lead + bit;
        at             = byte - lead - (pos < 0 ? 8 : 0);
        odd            = (pos >> 5) & 1;
        sh             = pos & 31;
    }
};
struct q4m_stream {
    uint32_t w[4];  // the words loaded that matter: w[0 .. 1] the older 8 bytes, w[2 .. 3] the younger

    Q4_DEV void open(const uint8_t * row, const q4m_place & p) {
        const q4x_w2 a = q4x_rd8(row + p.at), b = q4x_rd8(row + p.at + 8);
        w[0] = a.v[0], w[1] = a.v[1], w[2] = b.v[0], w[3] = b.v[1];
    }
    Q4_DEV void take(const q4m_place & p, uint32_t (&t)[2]) const {
        const uint32_t a = p.odd != 0 ? w[1] : w[0], b = p.odd != 0 ? w[2] : w[1], c = p.odd != 0 ? w[3] : w[2];
        t[0]             = q4x_funnel(a, b, p.sh);
        t[1]             = q4x_funnel(b, c, p.sh);
    }
    // after take() for the oct-th eight bytes (it is on its way while those are worked on)
    Q4_DEV void next(const uint8_t * row, const q4m_place & p, int oct, bool load) {
        w[0] = w[2], w[1] = w[3];
        if (load) {
            const q4x_w2 a = q4x_rd8(row + p.at + 8 * (oct + 2));
            w[2] = a.v[0], w[3] = a.v[1];
        }
    }
};
struct q4m_no_place {
    Q4_DEV void set(const uint8_t *, int) {}
};

// A thread's 32 values of one weight row, eight at a time: begin(the row's round, the segment) starts the loads,
// take() packs the codes of the next eight and starts the loads after them (after the last there are none), value(i) is
// the i-th of the eight. `place`: what the thread's rows have in common in a round. `groups`: of how many work-groups a
// multiprocessor needs the registers.
template <uint32_t TYPE> struct q4m_segment;

// The factor and the minimum of the s-th 32 values of a Q4_K or Q5_K block, whose first 16 bytes are the same: scales
// and minima of 6 bits (q4d_k4_scale_min) in four words, the last with the top bits of the first two.
Q4_DEV void q4m_k4_factors(const uint8_t * b, int s, float & dl, float & ml) {
    const q4x_w2   f = q4x_rd8(b), m = q4x_rd8(b + 8);
    const uint32_t wd = f.v[0], a = f.v[1], b0 = m.v[0], b1 = m.v[1];
    const int      k  = 8 * (s & 3);
    const uint32_t sc = s < 4 ? (a >> k) & 63u : ((b1 >> k) & 15u) | ((a >> (k + 2)) & 48u);
    const uint32_t mn = s < 4 ? (b0 >> k) & 63u : ((b1 >> (k + 4)) & 15u) | ((b0 >> (k + 2)) & 48u);
    dl = q4_f16_to_f32((uint16_t) (wd & 0xffffu)) * (float) (int) sc;
    ml = q4_f16_to_f32((uint16_t) (wd >> 16)) * (float) (int) mn;
}

template <> struct q4m_segment<q4::T_Q4_K> {
    static constexpr int groups = 4;
    static constexpr int bytes = 2 * 144;  // of a round of a row
    using place                = q4m_no_place;
    q4x_w2               w;
    uint32_t             c[2];
    float                dl, ml;
    int                  ns;

    Q4_DEV void begin(const uint8_t * row, int seg, const place &) {
        q4m_k4_factors(row + 144 * (seg >> 3), seg & 7, dl, ml);
        ns = 4 * (seg & 1);
        load(row, seg, 0);
    }
    Q4_DEV void load(const uint8_t * row, int seg, int oct) {
        w = q4x_rd8(row + 144 * (seg >> 3) + 16 + 32 * ((seg & 7) >> 1) + 8 * oct);
    }
    Q4_DEV void codes() {
        c[0] = (w.v[0] >> ns) & 0x0f0f0f0fu;
        c[1] = (w.v[1] >> ns) & 0x0f0f0f0fu;
    }
    Q4_DEV void take(const uint8_t * row, int seg, int oct, const place &) {
        codes();
        if (oct < 3) {
            load(row, seg, oct + 1);
        }
    }
    Q4_DEV float value(int i) const {
        const uint32_t t = c[i >> 2];
        float          u;
        switch (i & 3) {
            case 0: u = q4_as_f32(q4x_mask_or(t, 0x0000000fu, 0x4b000000u)) - 8388608.0f; break;
            case 1: u = q4_as_f32(q4x_mask_or(t, 0x00000f00u, 0x47000000u)) - 32768.0f; break;
            case 2: u = q4_as_f32(q4x_mask_or(t, 0x000f0000u, 0x43000000u)) - 128.0f; break;
            default: u = q4_as_f32(q4x_mask_or(t >> 8, 0x000f0000u, 0x43000000u)) - 128.0f; break;
        }
        return q4_fma(dl, u, -ml);
    }
};

template <> struct q4m_segment<q4::T_Q5_K> {
    static constexpr int groups = 4;
    static constexpr int bytes = 2 * 176;  // of a round of a row
    using place                = q4m_no_place;
    q4x_w2               l, h;
    uint32_t             c[2];
    float                dl, ml;
    int                  ns, rot;

    Q4_DEV void begin(const uint8_t * row, int seg, const place &) {
        const int s = seg & 7;
        q4m_k4_factors(row + 176 * (seg >> 3), s, dl, ml);
        ns  = 4 * (s & 1);
        rot = (s + 28) & 31;  // brings the fifth bits, bit s of every byte, to bit 4
        load(row, seg, 0);
    }
    Q4_DEV void load(const uint8_t * row, int seg, int oct) {
        const uint8_t * b = row + 176 * (seg >> 3) + 8 * oct;
        l                 = q4x_rd8(b + 48 + 32 * ((seg & 7) >> 1));
        h                 = q4x_rd8(b + 16);
    }
    Q4_DEV void take(const uint8_t * row, int seg, int oct, const place &) {
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            c[i] = q4x_pick(l.v[i] >> ns, q4x_funnel(h.v[i], h.v[i], rot), 0x0f0f0f0fu);
        }
        if (oct < 3) {
            load(row, seg, oct + 1);
        }
    }
    Q4_DEV float value(int i) const {
        const uint32_t t = c[i >> 2];
        float          u;
        switch (i & 3) {
            case 0: u = q4_as_f32(q4x_mask_or(t, 0x0000001fu, 0x4b000000u)) - 8388608.0f; break;
            case 1: u = q4_as_f32(q4x_mask_or(t, 0x00001f00u, 0x47000000u)) - 32768.0f; break;
            case 2: u = q4_as_f32(q4x_mask_or(t, 0x001f0000u, 0x43000000u)) - 128.0f; break;
            default: u = q4_as_f32(q4x_mask_or(t >> 8, 0x001f0000u, 0x43000000u)) - 128.0f; break;
        }
        return q4_fma(dl, u, -ml);
    }
};

template <> struct q4m_segment<q4::T_Q6_K> {
    static constexpr int groups = 4;
    static constexpr int bytes = 2 * 210;
    struct place {
        q4m_place l, h;  // the low bits of a code are read to bit 0 of its byte, the two high ones to bit 4
        Q4_DEV void set(const uint8_t * row, int seg) {
            const int b = 210 * (seg >> 3), half = (seg & 7) >> 2, qq = seg & 3;
            l.set(row, b + 64 * half + 32 * (qq & 1), 4 * (qq >> 1));
            h.set(row, b + 128 + 32 * half, 2 * qq - 4);
        }
    };
    q4m_stream           l, h;
    uint32_t             c[2];
    float                s, off, later;  // the scale of these eight, 160 times it, and the scale of the last sixteen

    Q4_DEV void begin(const uint8_t * row, int seg, const place & p) {
        const uint16_t * b  = reinterpret_cast<const uint16_t *>(row + 210 * (seg >> 3));
        const uint32_t   sc = b[96 + (seg & 7)];  // two int8
        const float      d  = q4_f16_to_f32(b[104]);
        s                   = d * (float) (int) (int8_t) (sc & 0xffu);
        later               = d * (float) (int) (int8_t) (sc >> 8);
        l.open(row, p.l);
        h.open(row, p.h);
    }
    Q4_DEV void take(const uint8_t * row, int, int oct, const place & p) {
        uint32_t a[2], b[2];
        l.take(p.l, a);
        h.take(p.h, b);
        c[0] = q4x_pick(a[0], b[0], 0x0f0f0f0fu);
        c[1] = q4x_pick(a[1], b[1], 0x0f0f0f0fu);
        s    = oct == 2 ? later : s;
        off  = 160.0f * s;
        if (oct < 3) {
            l.next(row, p.l, oct, true);
            h.next(row, p.h, oct, true);
        }
    }
    Q4_DEV float value(int i) const {
        const uint32_t t = c[i >> 2];
        switch (i & 3) {
            case 0: return s * (q4_as_f32(q4x_mask_or(t, 0x0000003fu, 0x4b000000u)) - 8388640.0f);  // 2^23 + 32
            case 1: return s * (q4_as_f32(q4x_mask_or(t, 0x00003f00u, 0x47000000u)) - 32800.0f);    // 2^15 + 32
            // 2^7 + u: with a factor this small s (2^7 + 32) is exact, and so is the fused result
            case 2: return q4_fma(s, q4_as_f32(q4x_mask_or(t, 0x003f0000u, 0x43000000u)), -off);
            default: return q4_fma(s, q4_as_f32(q4x_mask_or(t >> 8, 0x003f0000u, 0x43000000u)), -off);
        }
    }
};

template <> struct q4m_segment<q4::T_Q8_0> {
    static constexpr int groups = 5;
    static constexpr int bytes = 16 * 34;
    struct place {
        q4m_place s;
        Q4_DEV void set(const uint8_t * row, int seg) { s.set(row, 34 * seg + 2, 0); }
    };
    q4m_stream           s;
    uint32_t             c[2];
    float                d, off;  // the block's factor, and 384 times it

    Q4_DEV void begin(const uint8_t * row, int seg, const place & p) {
        d   = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(row + 34 * seg));
        off = 384.0f * d;
        s.open(row, p.s);
    }
    Q4_DEV void take(const uint8_t * row, int, int oct, const place & p) {
        s.take(p.s, c);
        if (oct < 3) {
            s.next(row, p.s, oct, oct < 2 || !p.s.aligned());  // (a matrix may end with this block)
        }
    }
    Q4_DEV float value(int i) const {  // (a code with its top bit turned is q + 128)
        const uint32_t t = c[i >> 2];
        switch (i & 3) {
            case 0: return d * q4d_i8_first(t);
            case 1: return d * q4d_i8_second(t);
            // 2^8 + 128 + q: d (2^8 + 128) is exact, and so is the fused result
            case 2: return q4_fma(d, q4_as_f32(q4x_mask_xor(t >> 1, 0x007f8000u, 0x43c00000u)), -off);
            default: return q4_fma(d, q4_as_f32(q4x_mask_xor(t >> 9, 0x007f8000u, 0x43c00000u)), -off);
        }
    }
};

template <> struct q4m_segment<q4::T_BF16> {
    static constexpr int groups = 5;
    static constexpr int bytes = 2 * q4m_round;
    using place                = q4m_no_place;
    q4x_w2               w[2], c[2];

    Q4_DEV void begin(const uint8_t * row, int seg, const place &) {
        w[0] = q4x_rd8(row + 64 * seg);
        w[1] = q4x_rd8(row + 64 * seg + 8);
    }
    Q4_DEV void take(const uint8_t * row, int seg, int oct, const place &) {
        c[0] = w[0], c[1] = w[1];
        if (oct < 3) {
            w[0] = q4x_rd8(row + 64 * seg + 16 * (oct + 1));
            w[1] = q4x_rd8(row + 64 * seg + 16 * (oct + 1) + 8);
        }
    }
    Q4_DEV float value(int i) const {
        const uint32_t t = c[i >> 2].v[(i >> 1) & 1];
        return q4_as_f32((i & 1) != 0 ? t & 0xffff0000u : t << 16);
    }
};

template <> struct q4m_segment<q4::T_F32> {
    static constexpr int groups = 5;
    static constexpr int bytes = 4 * q4m_round;
    using place                = q4m_no_place;
    float4               w[2], c[2];

    Q4_DEV void begin(const uint8_t * row, int seg, const place &) {
        const float * p = reinterpret_cast<const float *>(row) + 32 * seg;
        w[0]            = q4x_rd16(p);
        w[1]            = q4x_rd16(p + 4);
    }
    Q4_DEV void take(const uint8_t * row, int seg, int oct, const place &) {
        c[0] = w[0], c[1] = w[1];
        if (oct < 3) {
            const float * p = reinterpret_cast<const float *>(row) + 32 * seg + 8 * (oct + 1);
            w[0]            = q4x_rd16(p);
            w[1]            = q4x_rd16(p + 4);
        }
    }
    Q4_DEV float value(int i) const {
        const float4 v = c[i >> 2];
        switch (i & 3) {
            case 0: return v.x;
            case 1: return v.y;
            case 2: return v.z;
            default: return v.w;
        }
    }
};

template <int NT, uint32_t TYPE> Q4_DEV void q4k_gemm_wide(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == q4m_nt, "q4k_gemm_wide: NT is 128 (8 groups of 16 lanes)");
    using S         = q4m_segment<TYPE>;
    const int tid   = it.tid(), l = tid & 15;
    const int r0    = it.bx() * q4m_block + q4m_rows * (tid >> 4), t0 = it.by() * q4m_cols;
    const int nr    = a.w.n_in / q4m_round;
    q4f_w4 *  xs    = reinterpret_cast<q4f_w4 *>(lds);
    float     acc[q4m_rows][q4m_cols];
    S         w[q4m_rows];
    // (a row past the end reads the last one, a column past the end the first of the work-group: not stored)
    const uint8_t * row[q4m_rows];
    Q4_UNROLL
    for (int i = 0; i < q4m_rows; ++i) {
        const int r = r0 + i < a.w.n_out ? r0 + i : a.w.n_out - 1;
        row[i]      = a.w.data + (uint64_t) r * a.w.row_bytes;
        Q4_UNROLL
        for (int c = 0; c < q4m_cols; ++c) {
            acc[i][c] = 0.0f;
        }
    }
    typename S::place p;
    for (int n = 0; n < nr; ++n) {
        p.set(row[0], l);
        Q4_UNROLL
        for (int i = 0; i < q4m_rows; ++i) {
            w[i].begin(row[i], l, p);  // on its way while the inputs are staged
        }
        // the inputs this thread stages: four values of lane l's segment, from 4 (tid >> 4) on, of twice four columns
        const float * const x = a.x + q4m_round * n + 32 * l + 4 * (tid >> 4);
        for (int half = 0; half < 2; ++half) {
            q4f_w4 * const to = xs + (8 * (tid >> 4) + half) * 16 + l;
            float4         v[4];
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                const int t = t0 + 4 * half + c;
                v[c]        = q4x_rd16(x + (int64_t) (t < a.T ? t : t0) * a.ldx);
            }
            q4f_st16(to, {{q4_as_u32(v[0].x), q4_as_u32(v[1].x), q4_as_u32(v[2].x), q4_as_u32(v[3].x)}});
            q4f_st16(to + 32, {{q4_as_u32(v[0].y), q4_as_u32(v[1].y), q4_as_u32(v[2].y), q4_as_u32(v[3].y)}});
            q4f_st16(to + 64, {{q4_as_u32(v[0].z), q4_as_u32(v[1].z), q4_as_u32(v[2].z), q4_as_u32(v[3].z)}});
            q4f_st16(to + 96, {{q4_as_u32(v[0].w), q4_as_u32(v[1].w), q4_as_u32(v[2].w), q4_as_u32(v[3].w)}});
        }
        q4_sync(it);
        const q4f_w4 * xk = xs + l;
        for (int oct = 0; oct < 4; ++oct) {
            Q4_UNROLL
            for (int i = 0; i < q4m_rows; ++i) {
                w[i].take(row[i], l, oct, p);
            }
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const q4f_w4 xa = q4f_ld16(xk + 32 * k), xb = q4f_ld16(xk + 32 * k + 16);
                Q4_UNROLL
                for (int i = 0; i < q4m_rows; ++i) {
                    const float v = w[i].value(k);
                    Q4_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        acc[i][c]     = q4_fma(v, q4_as_f32(xa.v[c]), acc[i][c]);
                        acc[i][4 + c] = q4_fma(v, q4_as_f32(xb.v[c]), acc[i][4 + c]);
                    }
                }
            }
            xk += 256;
        }
        Q4_UNROLL
        for (int i = 0; i < q4m_rows; ++i) {
            row[i] += S::bytes;
        }
        q4_sync(it);  // the next round overwrites the inputs
    }
    Q4_UNROLL
    for (int i = 0; i < q4m_rows; ++i) {
        Q4_UNROLL
        for (int c = 0; c < q4m_cols; ++c) {
            const float v = q4_sum16(it, acc[i][c]);  // every lane (rule R5), rows and columns past the end included
            if (l == 0 && r0 + i < a.w.n_out && t0 + c < a.T) {
                q4k_mm_store<TYPE>(a, r0 + i, t0 + c, v);
            }
        }
    }
}

constexpr size_t q4m_lds = (size_t) q4m_round * q4m_cols * sizeof(float);

// ----------------------------------------------------------------------------------------------------------------
// the launcher (gpu/q4g_gemm_wide.cu: CUDA, HIP and the emulation), with q4g_gemm's argument

#if !defined(Q4_GPU_SYCL)
// whole rounds; the weight and its rows 8-byte aligned (F32: 16-byte; Q6_K rows of an odd number of rounds are not) and
// the inputs 16-byte; no grouped launch
inline bool q4g_gemm_wide_supported(const q4a_mm & a) {
    bool type = false;
#define Q4M_IS(T) type = type || a.w.type == q4::T_##T;
    Q4M_TYPES(Q4M_IS)
#undef Q4M_IS
    const uint32_t off = a.w.type == q4::T_F32 ? 15u : 7u;
    return type && a.w.n_in > 0 && a.w.n_in % q4m_round == 0 && a.w.n_out > 0 && a.T > 0 && a.w.data != nullptr &&
           a.w.experts == nullptr && a.cols == nullptr && a.tiles == nullptr && ((uintptr_t) a.w.data & off) == 0u &&
           (a.w.row_bytes & off) == 0u && ((uintptr_t) a.x & 15u) == 0u && a.ldx % 4 == 0;
}
void q4g_gemm_wide(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_wide_check();  // at context creation (rule R4)
#endif
