// Project Maya - qwen4moe
//
// q4k_moe_ram.h - the routed experts of a layer that keeps some of them outside VRAM (q4_wdesc::experts: the table
// points into pinned RAM for those, and the kernel reads them over the bus):
//   q4k_moe_up_ram<NT, TYPE>              grid (ceil(n_ff / 16), k_il, T): the result of q4k_moe_up (gpu/q4k_moe.h);
//   q4k_moe_down_ram<NT, TYPE>            grid (ceil(n_embd / 16), T): the result of q4k_moe_down;
//   q4k_moevf_gu_swiglu_ram<NT, TYPE, P>  grid (ceil(n_ff / 16), T * k_il): the result of q4k_moevf_gu_swiglu_cu
//                                         (gpu/q4k_moefast.h).
//
// Why: those kernels load each weight where it lies, a byte or a word at a time. In VRAM that is as fast as a copy,
// but over the bus every such load is a request of its own (on a GTX 1050 behind PCIe 3.0 x16, for quantised rows of
// 2048 values, 3 to 54 times the time of these kernels). Here a work-group owns the 16 rows of a tile, copies them into
// group-local memory with 16-byte loads (q4f_fetch) and decodes the copy. Rows too long for the 16 KB staging area go
// through it in equal pieces (q4r_pieces).
//
// Same bits: a value is decoded by the same decoder, lane l of a row's 16 takes the same segments in the same order
// into one accumulator, which it carries from piece to piece (a piece is a whole number of rounds of the 16 lanes),
// and the reductions, the SwiGLU and the sum over the slots are those of the kernels named above. So which kernel ran
// decides the speed only. tests/qwen4moe/gpu/test_moe.cpp and test_gemvf.cpp hold them to that.

#pragma once

#include "q4k_gemvf.h"
#include "q4k_moe.h"

#include <cstdint>

// ----------------------------------------------------------------------------------------------------------------
// the staging area: 16 rows of a tile, whole or in pieces

constexpr int q4r_nt = 256;  // 16 rows of 16 lanes

// 16-byte words that cover `bytes` bytes at any 2-byte aligned address
Q4_HD int q4r_words(uint64_t bytes) {
    return (int) ((bytes + 30u) / 16u);
}

// The pieces the rows of w are cut into: 1 when a tile's 16 rows fit what q4f_fetch brings at once, else the fewest
// equal pieces that do, each of whole blocks and of whole rounds of the 16 lanes (16 segments of q4_seg_len(n_in)
// values, GPU_DESIGN.md 5.3). 0: these kernels do not take w - no such cut, or rows of an odd number of bytes
// (q4f_fetch reads the ends of a run in 16-bit words) - and the kernels that read in place do.
inline int q4r_pieces(const q4_wdesc & w) {
    constexpr int cap = q4f_kmax * q4r_nt;
    int           qk = 0, bytes = 0;
    if (!q4d_block_of(w.type, qk, bytes) || w.n_in <= 0 || (w.row_bytes & 1u) != 0u) {
        return 0;
    }
    if (q4r_words(16u * w.row_bytes) <= cap) {
        return 1;
    }
    const int round = 16 * q4_seg_len(w.n_in);
    const int unit  = round > qk ? round : qk;  // both are powers of two
    for (int np = 2; np * unit <= w.n_in; ++np) {
        if (w.n_in % (np * unit) == 0 && 16 * q4r_words(w.row_bytes / (uint64_t) np) <= cap) {
            return np;
        }
    }
    return 0;
}

// the group-local memory of a launch
inline size_t q4r_lds(const q4_wdesc & w, int np) {
    const int words = np == 1 ? q4r_words(16u * w.row_bytes) : 16 * q4r_words(w.row_bytes / (uint64_t) np);
    return (size_t) 16 * (size_t) words;
}

// Piece c of np of the tile's rows (nrows rows of rb bytes from `tile`) into group-local memory, over the piece before
// it. Returns where row rho's piece begins there: at its address modulo 16, so words stay as aligned as in the tensor.
template <int NT>
Q4_DEV const uint8_t * q4r_stage(const q4_item & it, unsigned char * lds, const uint8_t * tile, uint64_t rb, int nrows,
                                 int np, int c, int rho) {
    const bool      whole = np == 1;  // the tile is one run of bytes; a piece of its rows is nrows runs
    const uint32_t  len   = (uint32_t) (whole ? (uint64_t) nrows * rb : rb / (uint64_t) np);
    const int       n16   = q4r_words(len);
    const int       nrun  = whole ? 1 : nrows;
    const uint8_t * s0    = tile + (uint64_t) c * len;
    q4f_w4          v[q4f_kmax];
    q4f_fetch<NT>(it, v, s0, rb, nrun, len, n16);
    q4_sync(it);  // every lane is done with the piece before
    q4f_put<NT>(it, lds, v, nrun * n16);
    q4_sync(it);
    return whole ? lds + ((uintptr_t) tile & 15u) + (uint64_t) rho * rb
                 : lds + 16 * rho * n16 + ((uintptr_t) (s0 + (uint64_t) rho * rb) & 15u);
}

// ----------------------------------------------------------------------------------------------------------------
// the canonical passes (q4k_moe.h)

// q4m_row_chain on a piece of a row: the same chain, from the accumulator the pieces before it left. x is read 16 bytes
// at a time where it is aligned for that (al).
template <uint32_t TYPE, int L>
Q4_DEV float q4r_row_chain(int lane, const uint8_t * row, int n, const float * x, bool al, float acc) {
    using D = q4d<TYPE>;
    for (int s = lane; s * L < n; s += 16) {
        const int e0 = s * L;
        if (e0 + L <= n) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            if constexpr (L >= 4) {
                if (al) {
                    Q4_UNROLL
                    for (int k = 0; k < L / 4; ++k) {
                        const q4f_w4 u = q4f_ld16(x + e0 + 4 * k);
                        acc            = q4x_fma(v[4 * k], q4_as_f32(u.v[0]), acc);
                        acc            = q4x_fma(v[4 * k + 1], q4_as_f32(u.v[1]), acc);
                        acc            = q4x_fma(v[4 * k + 2], q4_as_f32(u.v[2]), acc);
                        acc            = q4x_fma(v[4 * k + 3], q4_as_f32(u.v[3]), acc);
                    }
                    continue;
                }
            }
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                acc = q4x_fma(v[j], x[e0 + j], acc);
            }
        } else {
            for (int e = e0; e < n; ++e) {  // the tail of an element-type row, whose length L need not divide
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                acc = q4x_fma(v1[0], x[e], acc);
            }
        }
    }
    return acc;
}

// The canonical dots of the tile's rows with x[0 .. n): every lane of 16-group rho gets row rho's (0 past nrows).
template <int NT, uint32_t TYPE, int L>
Q4_DEV float q4r_row_dot(const q4_item & it, unsigned char * lds, const uint8_t * tile, uint64_t rb, int nrows, int n,
                         int np, const float * x) {
    const int  rho = q4_group16(it);
    const int  nv  = n / np;  // the values of a piece, a multiple of 16 when there are several
    const bool al  = ((uintptr_t) x & 15u) == 0u;
    float      acc = 0.0f;
    for (int c = 0; c < np; ++c) {
        const uint8_t * row = q4r_stage<NT>(it, lds, tile, rb, nrows, np, c, rho);
        if (rho < nrows) {
            acc = q4r_row_chain<TYPE, L>(q4_lane16(it), row, nv, x + c * nv, al, acc);
        }
    }
    return q4_sum16(it, acc);
}

// The segment length of the shortest row of a type with QK values per block (q4_seg_len(QK)). The passes start at
// L = 32 and step down to the length of the rows at hand, no further than this: a kernel holds no code for lengths its
// type cannot have (device memory on a small card).
Q4_HD constexpr int q4r_min_seg(int qk) {
    return qk >= 512 ? 32 : qk >= 256 ? 16 : qk >= 128 ? 8 : qk >= 64 ? 4 : qk >= 32 ? 2 : 1;
}

template <int NT, uint32_t TYPE, int L = 32>
Q4_DEV void q4r_up_rows(const q4_item & it, unsigned char * lds, const q4a_moe & a, int np, int e, const float * x,
                        float * act_row) {
    if constexpr (L > q4r_min_seg(q4d<TYPE>::QK)) {
        if (q4_seg_len(a.n_embd) < L) {
            q4r_up_rows<NT, TYPE, L / 2>(it, lds, a, np, e, x, act_row);
            return;
        }
    }
    const bool       merged = a.gate_up.data != nullptr || a.gate_up.experts != nullptr;
    const q4_wdesc & wg     = merged ? a.gate_up : a.gate;
    const q4_wdesc & wu     = merged ? a.gate_up : a.up;
    const uint64_t   rb     = wg.row_bytes;  // the up rows' too (q4g_moe_up_ram_supported)
    const int        r0     = 16 * it.bx();
    const int        nrows  = a.n_ff - r0 < 16 ? a.n_ff - r0 : 16;
    const int        rho    = q4_group16(it);
    const uint8_t *  tile   = q4d_expert(wg, e) + (uint64_t) r0 * rb;
    float            vg = 0.0f, vu = 0.0f;
    for (int half = 0; half < 2; ++half) {  // the gate rows, then the up rows
        vg   = vu;
        vu   = q4r_row_dot<NT, TYPE, L>(it, lds, tile, rb, nrows, a.n_embd, np, x);
        tile = q4d_expert(wu, e) + (uint64_t) (merged ? r0 + a.n_ff : r0) * rb;
    }
    if (rho < nrows && q4_lane16(it) == 0) {
        act_row[r0 + rho] = q4x_silu(vg) * vu;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_up_ram(const q4_item & it, unsigned char * lds, const q4a_moe & a, int np) {
    static_assert(NT == q4r_nt, "q4k_moe_up_ram: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    const int e = a.sel[(int64_t) t * a.lsel + j];
    if (!q4m_expert_live(a.down, e)) {
        return;  // the CPU lane computes the slot, as in q4k_moe_up; the whole work-group agrees
    }
    q4r_up_rows<NT, TYPE>(it, lds, a, np, e, a.cur + (int64_t) t * a.ldx, a.act + ((int64_t) t * a.k0 + j) * a.lda);
}

template <int NT, uint32_t TYPE, int L = 32>
Q4_DEV void q4r_down_rows(const q4_item & it, unsigned char * lds, const q4a_moe & a, int np) {
    if constexpr (L > q4r_min_seg(q4d<TYPE>::QK)) {
        if (q4_seg_len(a.n_ff) < L) {
            q4r_down_rows<NT, TYPE, L / 2>(it, lds, a, np);
            return;
        }
    }
    const int      t     = it.by();
    const int      r0    = 16 * it.bx();
    const int      nrows = a.n_embd - r0 < 16 ? a.n_embd - r0 : 16;
    const int      r     = r0 + q4_group16(it);
    const bool     on    = r < a.n_embd;
    const uint64_t rb    = a.down.row_bytes;
    float          moe   = 0.0f;
    for (int j = 0; j < a.k_il; ++j) {
        const int64_t   slot = (int64_t) t * a.k0 + j;
        const float *   x    = a.act + slot * a.lda;
        const uint8_t * base = q4d_expert(a.down, a.sel[(int64_t) t * a.lsel + j]);
        float           d    = 0.0f;
        if (base != nullptr) {
            d = q4r_row_dot<NT, TYPE, L>(it, lds, base + (uint64_t) r0 * rb, rb, nrows, a.n_ff, np, x);
        } else if (on) {
            d = a.lane[slot * a.ldlane + r];
        }
        const float v = d * a.wts[(int64_t) t * a.lwt + j];
        moe           = j == 0 ? v : moe + v;
    }
    if (on && q4_lane16(it) == 0) {
        a.out[(int64_t) t * a.ldo + r] = moe + a.sh[(int64_t) t * a.ldh + r];
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_down_ram(const q4_item & it, unsigned char * lds, const q4a_moe & a, int np) {
    static_assert(NT == q4r_nt, "q4k_moe_down_ram: NT is 256");
    q4r_down_rows<NT, TYPE>(it, lds, a, np);
}

// ----------------------------------------------------------------------------------------------------------------
// the fast gate/up pass with its SwiGLU (q4k_moefast.h)

// The types of this pass: those the fast family reads in place because their rows of 2048 values are too long for the
// staged kernel q4k_moevf_gu_swiglu (Q4_K, and Q4_MOEF_WIDE_TYPES of q4k_moefast.h). It takes shorter rows as well.
#define Q4_MOER_TYPES(X) X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(IQ4_NL)

// The integer dots of the tile's rows with the activation codes xr (one row of q4k_quantf<P>): lane l takes the units
// of 32 values l, l + 16, ... of a row in increasing order, as q4k_moevf_body does.
template <int NT, uint32_t TYPE, int P>
Q4_DEV float q4r_code_dot(const q4_item & it, unsigned char * lds, const uint8_t * tile, uint64_t rb, int nrows, int n,
                          int np, const float * xr) {
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    static_assert(Q::ok, "q4r_code_dot: integer decoder required");
    const int     rho = q4_group16(it);
    const int     nb  = n / 32;
    const int     nu  = nb / np;  // the units of a piece
    const float * ds  = xr + P * (n / 4);
    float         acc = 0.0f;
    for (int c = 0; c < np; ++c) {
        const uint8_t * row = q4r_stage<NT>(it, lds, tile, rb, nrows, np, c, rho);
        if (rho < nrows) {
            for (int u = q4_lane16(it); u < nu; u += 16) {
                const int e0 = 32 * u;
                const int ub = c * nu + u;
                int       w[8];
                float     sc[Q::NS];
                float     off = 0.0f;
                Q::run(row + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, w, sc, off);
                const int * q  = (const int *) xr + 8 * P * ub;
                const float wv = q4f_unit_dot<Q, P>(w, sc, off, q, Q::OFF ? ds[nb + ub] : 0.0f);
                acc            = q4_fma(ds[ub], wv, acc);
            }
        }
    }
    return q4_sum16(it, acc);
}

template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_gu_swiglu_ram(const q4_item & it, unsigned char * lds, const q4a_moevf & g, const q4_wdesc & up,
                                    int np) {
    static_assert(NT == q4r_nt, "q4k_moevf_gu_swiglu_ram: NT is 256");
    const q4a_mm &  a     = g.mm;
    const int       t     = it.by() / g.k_il;
    const int       j     = it.by() - t * g.k_il;
    const int       r0    = 16 * it.bx();
    const int       nrows = a.w.n_out - r0 < 16 ? a.w.n_out - r0 : 16;
    const int       rho   = q4_group16(it);
    const uint64_t  rb    = a.w.row_bytes;
    const int64_t   slot  = (int64_t) t * g.k0 + j;
    const int       e     = g.sel[slot] >= 0 ? g.sel[slot] : 0;
    const uint8_t * bg    = q4d_expert(a.w, e);
    const uint8_t * bu    = q4d_expert(up, e);
    if (bg == nullptr || bu == nullptr) {
        return;  // not on this device: its act row is another's, as in q4k_moevf_gu_swiglu_cu
    }
    const float * xr = g.x + (int64_t) t * g.ldx;
    float         sg = 0.0f, su = 0.0f;
    for (int half = 0; half < 2; ++half) {  // the gate rows, then the up rows
        sg = su;
        su = q4r_code_dot<NT, TYPE, P>(it, lds, bg + (uint64_t) r0 * rb, rb, nrows, a.w.n_in, np, xr);
        bg = bu;
    }
    if (rho < nrows && q4_lane16(it) == 0) {
        g.y[slot * g.ldy + r0 + rho] = q4x_silu(sg) * su;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launchers of the canonical passes (gpu/q4g_moe_ram.cu: CUDA, HIP and the emulation): the arguments of q4g_moe_up
// and q4g_moe_down; *_supported says whether the kernels take the weights (their type and row length). The fast pass is
// launched by q4g_moef_gu_swiglu (gpu/q4g_moefast.cu).

#if !defined(Q4_GPU_SYCL)
inline bool q4g_moe_up_ram_supported(const q4a_moe & a) {
    if (q4a_moe_merged(a)) {
        return q4r_pieces(a.gate_up) > 0;
    }
    return a.up.type == a.gate.type && a.up.row_bytes == a.gate.row_bytes && q4r_pieces(a.gate) > 0;
}

inline bool q4g_moe_down_ram_supported(const q4a_moe & a) {
    return q4r_pieces(a.down) > 0;
}

void q4g_moe_up_ram(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_down_ram(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_ram_check();  // at context creation (rule R4)
#endif
