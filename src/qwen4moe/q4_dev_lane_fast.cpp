// Project Maya - qwen4moe
//
// q4_dev_lane_fast.cpp - GGUF routed experts on the host in the arithmetic of the card's fast passes
// (q4_dev_lane_fast.h), with AVX2.
//
// How the weights are read. A block of 256 of them is eight registers: register j holds weights 16 j .. 16 j + 15 in
// its low half and 128 + 16 j .. 143 + 16 j in its high one, as bytes, and the activation codes lie in memory in that
// order. The eight units of 32 values of a block (its scales, and the lanes of the card's sum) then come out side by
// side in one register, in order. The codebook formats are looked up as magnitudes, 8 or 4 at a time, and the signs go
// to the activation codes; vpmaddubsw multiplies and adds in pairs, which fits 16 bits for every format here.
//
// Unpacking the weights is two thirds of the work of a product. The inputs of a step that want the same expert are
// therefore multiplied together, up to eight at a time: the weights are unpacked once for all of them (NC below).
//
// The block formats are those of ggml (llama.cpp ggml-quants.c, MIT) as q4_quant.cpp and gpu/q4k_decode.h read them;
// the code here is written for this engine.

#include "q4_dev_lane_fast.h"

#include "cpu/q4_cpu.h"
#include "q4_dev_lane_fitq.h"  // q4_lane_pool
#include "q4_exact.h"
#include "q4_gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    define Q4_LANE_FAST 1
#    include <immintrin.h>
#    define GGML_COMMON_DECL_CPP
#    define GGML_COMMON_IMPL_CPP
#    include "../../third_party/ggml/ggml-common.h"
#endif

namespace {

std::string num(int64_t v) {
    return std::to_string((long long) v);
}

constexpr int k_block = 256;  // values of a weight block of every format here
constexpr int k_unit  = 32;   // values under one scale of the activations

#if defined(Q4_LANE_FAST)

#    if defined(__GNUC__) || defined(__clang__)
#        define Q4_LANE_TARGET __attribute__((target("avx2,fma,f16c")))
#        define Q4_LANE_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) inline
#    else
#        define Q4_LANE_TARGET
#        define Q4_LANE_INLINE __forceinline
#    endif

// ----------------------------------------------------------------------------------------------------------------
// constants and codebooks, in memory (built once: q4_lane_fast)

struct alignas(64) tables {
    int8_t   sign_at[8][32];  // register j: byte 2 j of a half eight times, then byte 2 j + 1
    uint8_t  bit[32];         // 1, 2, 4 .. 128, again and again
    uint8_t  odd[32];         // 128 for a nibble with an odd number of ones
    int8_t   nl[32], nib[32];
    int16_t  one[16], c254[16], idx9[16], idx_hi[16], idx_bit8[16], sign7[16];
    int8_t   s_hi[2][32], x3_sign[2][32], s3_hi[4][32];
    int16_t  s_mul[16], x3_mul[16], s3_mul[16];
    int32_t  shift4[8], shift2[8], low4[8], low2[8], bias[8];
    float    half[8], quarter[8], eighth[8];
    uint64_t iq2xs[512], iq2s[1024];  // the codebooks
    uint32_t iq3xxs[256], iq3s[512];

    tables() {
        std::memset(this, 0, sizeof(*this));
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 8; ++j) {
                sign_at[j][i] = (int8_t) (2 * j + (i % 16) / 8);
            }
            int ones = 0;
            for (int b = 0; b < 4; ++b) {
                ones += ((i % 16) >> b) & 1;
            }
            bit[i] = (uint8_t) (1u << (i % 8));
            odd[i] = (uint8_t) (ones % 2 * 128);
            nl[i]  = kvalues_iq4nl[i % 16];
            nib[i] = 15;
            // IQ2_S: the byte with the high index bits of word i / 2, words 0 .. 15 and 16 .. 31. IQ3_XXS: the 16 bits
            // with the seven sign bits of eight values, for units 0, 1 | 4, 5 and 2, 3 | 6, 7. IQ3_S: the byte with
            // the ninth index bits of a unit.
            static const int8_t at[8] = {0, 1, 0, 1, 1, 2, 2, 3};
            for (int h = 0; h < 2; ++h) {
                s_hi[h][i]    = (int8_t) (i % 2 != 0 ? -1 : 4 * h + i / 8);
                x3_sign[h][i] = (int8_t) (8 * h + 4 * (i % 16 / 8) + at[i % 8]);
            }
            for (int h = 0; h < 4; ++h) {
                s3_hi[h][i] = (int8_t) (i % 2 != 0 ? -1 : 2 * h + i / 16);
            }
        }
        for (int i = 0; i < 16; ++i) {
            static const int16_t x3[4] = {256, 2, 4, 8};  // brings the seven bits to bits 8 .. 14
            one[i]      = 1;
            c254[i]     = 254;
            idx9[i]     = 511;
            idx_hi[i]   = 0x300;
            idx_bit8[i] = 0x100;
            sign7[i]    = 0x7f00;
            s_mul[i]    = (int16_t) (256 >> (2 * (i % 4)));
            x3_mul[i]   = x3[i % 4];
            s3_mul[i]   = (int16_t) (256 >> (i % 8));
        }
        for (int i = 0; i < 8; ++i) {
            shift4[i]  = 4 * i;
            shift2[i]  = 2 * i;
            low4[i]    = 15;
            low2[i]    = 3;
            bias[i]    = 32;
            half[i]    = 0.5f;
            quarter[i] = 0.25f;
            eighth[i]  = 0.125f;
        }
        std::copy(iq2xs_grid, iq2xs_grid + 512, iq2xs);
        std::copy(iq2s_grid, iq2s_grid + 1024, iq2s);
        std::copy(iq3xxs_grid, iq3xxs_grid + 256, iq3xxs);
        std::copy(iq3s_grid, iq3s_grid + 512, iq3s);
    }
};

const tables & the_tables() {
    static const tables t;
    return t;
}

// ----------------------------------------------------------------------------------------------------------------
// one activation row: rounded as q4k_quantf does it

struct codes {
    const int8_t * q;  // [blocks][P][256] in the order of the weights' registers: h, then for P = 2 l
    const float *  d;  // [units] the scales
    const float *  s;  // [units] the sums of the codes
};

Q4_LANE_INLINE __m256i load(const void * p) {
    return _mm256_loadu_si256(static_cast<const __m256i *>(p));
}
Q4_LANE_INLINE __m256i aligned(const void * p) {
    return _mm256_load_si256(static_cast<const __m256i *>(p));
}

// where value i of unit u of a block lies among its 256 codes
int code_at(int u, int i) {
    return 64 * (u % 4) + 32 * (i / 16) + 16 * (u / 4) + i % 16;
}

// The card's conversion of rint(e) to an integer: what is not a number is 0, what does not fit the nearest that
// does.
uint32_t card_int(float e) {
    if (e != e) {
        return 0;
    }
    return e >= 0x1p31f ? 0x7fffffffu : e <= -0x1p31f ? 0x80000000u : (uint32_t) (int32_t) std::nearbyint(e);
}

// A unit that is not all finite (the maximum passes over what is not a number, unless nothing else is there), or so
// small that 127 / m overflows.
template <int P> void round_odd_unit(const float * x, int8_t * q, int u, float & d, float & s) {
    float m = std::fabs(x[0]);
    for (int i = 1; i < k_unit; ++i) {
        m = std::fmax(m, std::fabs(x[i]));
    }
    const float id  = m > 0.0f ? 127.0f / m : 0.0f;
    uint32_t    sum = 0;
    for (int i = 0; i < k_unit; ++i) {
        const float    e = x[i] * id;
        const uint32_t h = card_int(e), l = P == 2 ? card_int((e - (float) (int32_t) h) * 254.0f) : 0u;
        q[code_at(u, i)] = (int8_t) (uint8_t) h;
        if (P == 2) {
            q[k_block + code_at(u, i)] = (int8_t) (uint8_t) l;
        }
        sum += P == 2 ? 254u * h + l : h;
    }
    d = P == 2 ? m / 32258.0f : m / 127.0f;
    s = (float) (int32_t) sum;
}

Q4_LANE_INLINE void store_unit(const __m256i (&c)[4], int8_t * q, int u) {  // 32 int32 as bytes into their places
    const __m256i w = _mm256_packs_epi16(_mm256_packs_epi32(c[0], c[1]), _mm256_packs_epi32(c[2], c[3]));
    const __m256i b = _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm_store_si128(reinterpret_cast<__m128i *>(q + code_at(u, 0)), _mm256_castsi256_si128(b));
    _mm_store_si128(reinterpret_cast<__m128i *>(q + code_at(u, 16)), _mm256_extracti128_si256(b, 1));
}

// n values, a whole number of blocks
template <int P> Q4_LANE_TARGET void round_row(const float * x, int n, int8_t * q, float * d, float * s) {
    const __m256i no_sign = _mm256_set1_epi32(0x7fffffff);
    for (int u = 0; u < n / k_unit; ++u, x += k_unit) {
        int8_t * const at = q + (size_t) (u / 8) * P * k_block;
        __m256         v[4];
        __m256i        top = _mm256_setzero_si256();  // the largest |x|, by its bits (they are in the same order)
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(x + 8 * i);
            top  = _mm256_max_epi32(top, _mm256_and_si256(_mm256_castps_si256(v[i]), no_sign));
        }
        __m128i t = _mm_max_epi32(_mm256_castsi256_si128(top), _mm256_extracti128_si256(top, 1));
        t         = _mm_max_epi32(t, _mm_shuffle_epi32(t, 0x4E));
        t         = _mm_max_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        const float m = _mm_cvtss_f32(_mm_castsi128_ps(t));
        if (_mm_cvtsi128_si32(t) >= 0x7f800000 || (m > 0.0f && m < 0x1p-120f)) {
            round_odd_unit<P>(x, at, u % 8, d[u], s[u]);
            continue;
        }
        const __m256 id = _mm256_set1_ps(m > 0.0f ? 127.0f / m : 0.0f);
        __m256i      h[4], l[4], sum = _mm256_setzero_si256();
        for (int i = 0; i < 4; ++i) {
            const __m256 e = _mm256_mul_ps(v[i], id);
            const __m256 r = _mm256_round_ps(e, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            h[i]           = _mm256_cvtps_epi32(r);
            l[i]           = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(e, r), _mm256_set1_ps(254.0f)));
            if (P == 2) {
                sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(h[i], _mm256_set1_epi32(254)));
            }
            sum = _mm256_add_epi32(sum, P == 2 ? l[i] : h[i]);
        }
        store_unit(h, at, u % 8);
        if (P == 2) {
            store_unit(l, at + k_block, u % 8);
        }
        __m128i a = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        a         = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
        a         = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
        s[u]      = (float) _mm_cvtsi128_si32(a);
        d[u]      = P == 2 ? m / 32258.0f : m / 127.0f;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// products

// Register q of codes (at q + 256 the low halves of precision 2) times the magnitudes u, the codes negated where m is
// -1: neighbours added up. Precision 1: 16 sums as int16; 2: 8 sums of two neighbours of 254 h + l, as int32.
template <int P> Q4_LANE_INLINE __m256i finish_products(const tables & t, __m256i h, __m256i l) {
    if (P == 1) {
        return h;
    }
    return _mm256_add_epi32(_mm256_madd_epi16(h, aligned(t.c254)), _mm256_madd_epi16(l, aligned(t.one)));
}
template <int P> Q4_LANE_INLINE __m256i products(const tables & t, __m256i u, __m256i m, const int8_t * q) {
    const __m256i h = _mm256_maddubs_epi16(u, _mm256_sub_epi8(_mm256_xor_si256(m, aligned(q)), m));
    if (P == 1) {
        return h;
    }
    const __m256i l = _mm256_maddubs_epi16(u, _mm256_sub_epi8(_mm256_xor_si256(m, aligned(q + k_block)), m));
    return finish_products<P>(t, h, l);
}
// the same for weights w that are signed bytes (u: their magnitudes), and for unsigned ones
template <int P> Q4_LANE_INLINE __m256i products_signed(const tables & t, __m256i w, __m256i u, const int8_t * q) {
    const __m256i h = _mm256_maddubs_epi16(u, _mm256_sign_epi8(aligned(q), w));
    if (P == 1) {
        return h;
    }
    return finish_products<P>(t, h, _mm256_maddubs_epi16(u, _mm256_sign_epi8(aligned(q + k_block), w)));
}
template <int P> Q4_LANE_INLINE __m256i products_unsigned(const tables & t, __m256i u, const int8_t * q) {
    const __m256i h = _mm256_maddubs_epi16(u, aligned(q));
    return P == 1 ? h : finish_products<P>(t, h, _mm256_maddubs_epi16(u, aligned(q + k_block)));
}

Q4_LANE_INLINE __m256i add4(__m256i a, __m256i b, __m256i c, __m256i d) {  // lane k of a half: register k's half summed
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}

// Two scales a unit: the sums of its first 16 values (registers 0, 2, 4, 6) or of its last (1, 3, 5, 7).
// Two sums of two products fit 16 bits: the magnitudes are at most 43.
template <int P> Q4_LANE_INLINE __m256 half_sums(const tables & t, const __m256i * y) {
    if (P == 1) {
        const __m256i a = _mm256_madd_epi16(_mm256_hadd_epi16(y[0], y[2]), aligned(t.one));
        const __m256i b = _mm256_madd_epi16(_mm256_hadd_epi16(y[4], y[6]), aligned(t.one));
        return _mm256_cvtepi32_ps(_mm256_hadd_epi32(a, b));
    }
    return _mm256_cvtepi32_ps(add4(y[0], y[2], y[4], y[6]));
}
// One scale a unit. FITS: four products fit 16 bits (a magnitude of at most 64).
template <int P, bool FITS> Q4_LANE_INLINE __m256 unit_sums(const tables & t, const __m256i * y) {
    __m256i z[4];
#    if defined(__GNUC__) && !defined(__clang__)
#        pragma GCC unroll 4
#    endif
    for (int u = 0; u < 4; ++u) {
        const __m256i a = y[2 * u], b = y[2 * u + 1];
        if (P == 2) {
            z[u] = _mm256_add_epi32(a, b);
        } else if (FITS) {
            z[u] = _mm256_madd_epi16(_mm256_add_epi16(a, b), aligned(t.one));
        } else {
            z[u] = _mm256_add_epi32(_mm256_madd_epi16(a, aligned(t.one)), _mm256_madd_epi16(b, aligned(t.one)));
        }
    }
    return _mm256_cvtepi32_ps(add4(z[0], z[1], z[2], z[3]));
}

// ----------------------------------------------------------------------------------------------------------------
// the pieces of the formats

Q4_LANE_INLINE __m256 fp16_at(const uint8_t * p) {  // an FP16, in every lane
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm256_cvtph_ps(_mm_set1_epi16((short) h));
}
Q4_LANE_INLINE uint32_t word_at(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
Q4_LANE_INLINE __m256i two_halves(const uint8_t * lo, const uint8_t * hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(lo))),
                                   _mm_loadu_si128(reinterpret_cast<const __m128i *>(hi)), 1);
}

// Four entries of 8 bytes, or eight of 4, side by side. Each load repeats its entry in every place and a blend keeps
// one: an operation any port takes, where an insertion needs the only port for shuffles. (A blend with a whole register
// loaded around the entry is as short, but such loads cross cache lines, and pages, which older CPUs are slow at.)
Q4_LANE_INLINE __m256i everywhere(const uint64_t * p) {
    return _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
}
Q4_LANE_INLINE __m256i everywhere(const uint32_t * p) {
    return _mm256_broadcastd_epi32(_mm_cvtsi32_si128((int) *p));
}
Q4_LANE_INLINE __m256i entries4(const uint64_t * t, size_t a, size_t b, size_t c, size_t d) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(t + a)));
    v         = _mm256_blend_epi32(v, everywhere(t + b), 0x0C);
    v         = _mm256_blend_epi32(v, everywhere(t + c), 0x30);
    return _mm256_blend_epi32(v, everywhere(t + d), 0xC0);
}
template <class I> Q4_LANE_INLINE __m256i entries8(const uint32_t * t, const I * lo, const I * hi) {
    __m256i v = _mm256_castsi128_si256(_mm_cvtsi32_si128((int) t[(size_t) lo[0]]));
    v         = _mm256_blend_epi32(v, everywhere(t + (size_t) lo[1]), 0x02);
    v         = _mm256_blend_epi32(v, everywhere(t + (size_t) lo[2]), 0x04);
    v         = _mm256_blend_epi32(v, everywhere(t + (size_t) lo[3]), 0x08);
    v         = _mm256_blend_epi32(v, everywhere(t + (size_t) hi[0]), 0x10);
    v         = _mm256_blend_epi32(v, everywhere(t + (size_t) hi[1]), 0x20);
    v         = _mm256_blend_epi32(v, everywhere(t + (size_t) hi[2]), 0x40);
    return _mm256_blend_epi32(v, everywhere(t + (size_t) hi[3]), 0x80);
}

// The table indices of a block, computed as vectors and read back one by one. Volatile, so that they are: the compiler
// would take them out of the registers instead, two operations each where a load is one.
using index_t = volatile const uint16_t;

// 32 sign bytes, byte p for weights 8 p .. 8 p + 7: -1 in register j where a weight is negative
Q4_LANE_INLINE __m256i negative(const tables & t, __m256i signs, int j) {
    const __m256i bit = aligned(t.bit);
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(signs, aligned(t.sign_at[j])), bit), bit);
}
// the eighth sign of bytes with seven: an even number of minus signs
Q4_LANE_INLINE __m256i with_parity(const tables & t, __m256i s7) {
    const __m256i n = _mm256_and_si256(_mm256_xor_si256(s7, _mm256_srli_epi16(s7, 4)), aligned(t.nib));
    return _mm256_or_si256(s7, _mm256_shuffle_epi8(aligned(t.odd), n));
}

// ----------------------------------------------------------------------------------------------------------------
// the formats: value() gives v of the block's eight units (q4_dev_lane_fast.h, 2.) for NC inputs at once; q, s: per
// input the block's codes and their sums

#    if defined(__GNUC__) && !defined(__clang__)
#        define Q4_LANE_UNROLL _Pragma("GCC unroll 8")
#    else
#        define Q4_LANE_UNROLL
#    endif

struct iq2 {  // what IQ2_XS and IQ2_S share: scales of 16 weights, codebook entries of 8, d (0.5 + s) / 4
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const uint64_t * book, index_t * i,
                                     __m256i signs, const uint8_t * scales, const int8_t * const (&q)[NC],
                                     __m256 (&v)[NC]) {
        __m256i y[NC][8];
        Q4_LANE_UNROLL
        for (int j = 0; j < 8; ++j) {
            const __m256i u = entries4(book, i[2 * j], i[2 * j + 1], i[2 * j + 16], i[2 * j + 17]);
            const __m256i m = negative(t, signs, j);
            Q4_LANE_UNROLL
            for (int c = 0; c < NC; ++c) {
                y[c][j] = products<P>(t, u, m, q[c] + 32 * j);
            }
        }
        const __m256  d  = fp16_at(b);
        const __m256  d4 = _mm256_mul_ps(d, _mm256_load_ps(t.quarter)), d8 = _mm256_mul_ps(d, _mm256_load_ps(t.eighth));
        const __m256i z  = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(scales)));
        // (s d / 4 + d / 8 is exact: 16 significant bits)
        const __m256 c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(z, aligned(t.low4))), d4, d8);
        const __m256 c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(z, 4)), d4, d8);
        Q4_LANE_UNROLL
        for (int c = 0; c < NC; ++c) {
            v[c] = _mm256_fmadd_ps(c1, half_sums<P>(t, y[c] + 1), _mm256_mul_ps(c0, half_sums<P>(t, y[c])));
        }
    }
};

struct iq2_xs {
    // d | 32 times 9 index bits and 7 sign bits | 8 bytes of scales
    static constexpr int bytes = 74;
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const int8_t * const (&q)[NC],
                                     const float * const (&)[NC], __m256 (&v)[NC]) {
        alignas(32) uint16_t i[32];
        const __m256i        lo = load(b + 2), hi = load(b + 34);
        _mm256_store_si256(reinterpret_cast<__m256i *>(i), _mm256_and_si256(lo, aligned(t.idx9)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(i + 16), _mm256_and_si256(hi, aligned(t.idx9)));
        const __m256i s7 = _mm256_packus_epi16(_mm256_srli_epi16(lo, 9), _mm256_srli_epi16(hi, 9));
        iq2::value<P, NC>(t, b, t.iq2xs, i, with_parity(t, _mm256_permute4x64_epi64(s7, 0xD8)), b + 66, q, v);
    }
};

struct iq2_s {
    // d | 32 low index bytes | 32 sign bytes | 8 bytes of high index bits | 8 bytes of scales
    static constexpr int bytes = 82;
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const int8_t * const (&q)[NC],
                                     const float * const (&)[NC], __m256 (&v)[NC]) {
        alignas(32) uint16_t i[32];
        const __m256i high = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + 66)));
#    if defined(__GNUC__) && !defined(__clang__)
#        pragma GCC unroll 2
#    endif
        for (int h = 0; h < 2; ++h) {
            const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 2 + 16 * h)));
            const __m256i hi = _mm256_mullo_epi16(_mm256_shuffle_epi8(high, aligned(t.s_hi[h])), aligned(t.s_mul));
            _mm256_store_si256(reinterpret_cast<__m256i *>(i + 16 * h),
                               _mm256_or_si256(lo, _mm256_and_si256(hi, aligned(t.idx_hi))));
        }
        iq2::value<P, NC>(t, b, t.iq2s, i, load(b + 34), b + 74, q, v);
    }
};

struct iq3 {  // what IQ3_XXS and IQ3_S share: one scale a unit (c), codebook entries of 4 weights
    template <int P, int NC, class I>
    static Q4_LANE_INLINE void value(const tables & t, const uint32_t * book, const I * i, __m256i signs, __m256 scale,
                                     const int8_t * const (&q)[NC], __m256 (&v)[NC]) {
        __m256i y[NC][8];
        Q4_LANE_UNROLL
        for (int j = 0; j < 8; ++j) {
            const __m256i u = entries8(book, i + 4 * j, i + 4 * j + 32), m = negative(t, signs, j);
            Q4_LANE_UNROLL
            for (int c = 0; c < NC; ++c) {
                y[c][j] = products<P>(t, u, m, q[c] + 32 * j);
            }
        }
        Q4_LANE_UNROLL
        for (int c = 0; c < NC; ++c) {
            v[c] = _mm256_mul_ps(scale, unit_sums<P, true>(t, y[c]));
        }
    }
};

struct iq3_xxs {
    // d | 64 index bytes | 8 times four times 7 sign bits and 4 of scale; d (0.5 + s) / 2
    static constexpr int bytes = 98;
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const int8_t * const (&q)[NC],
                                     const float * const (&)[NC], __m256 (&v)[NC]) {
        const __m256i aux = load(b + 66);
        __m256i       w[2];
        for (int h = 0; h < 2; ++h) {
            const __m256i s = _mm256_mullo_epi16(_mm256_shuffle_epi8(aux, aligned(t.x3_sign[h])), aligned(t.x3_mul));
            w[h]            = _mm256_srli_epi16(_mm256_and_si256(s, aligned(t.sign7)), 8);
        }
        const __m256 d  = fp16_at(b);
        const __m256 d2 = _mm256_mul_ps(d, _mm256_load_ps(t.half)), d4 = _mm256_mul_ps(d, _mm256_load_ps(t.quarter));
        const __m256 c  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(aux, 28)), d2, d4);  // (exact)
        iq3::value<P, NC>(t, t.iq3xxs, b + 2, with_parity(t, _mm256_packus_epi16(w[0], w[1])), c, q, v);
    }
};

struct iq3_s {
    // d | 64 low index bytes | 8 bytes of ninth index bits | 32 sign bytes | 8 nibbles of scale; d (1 + 2 s)
    static constexpr int bytes = 110;
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const int8_t * const (&q)[NC],
                                     const float * const (&)[NC], __m256 (&v)[NC]) {
        alignas(32) uint16_t i[64];
        const __m256i high = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + 66)));
        for (int h = 0; h < 4; ++h) {
            const __m256i lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 2 + 16 * h)));
            const __m256i hi = _mm256_mullo_epi16(_mm256_shuffle_epi8(high, aligned(t.s3_hi[h])), aligned(t.s3_mul));
            _mm256_store_si256(reinterpret_cast<__m256i *>(i + 16 * h),
                               _mm256_or_si256(lo, _mm256_and_si256(hi, aligned(t.idx_bit8))));
        }
        const __m256i s4 = _mm256_srlv_epi32(_mm256_set1_epi32((int) word_at(b + 106)), aligned(t.shift4));
        const __m256  d  = fp16_at(b);
        const __m256  c  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(s4, aligned(t.low4))),
                                           _mm256_add_ps(d, d), d);  // (exact)
        iq3::value<P, NC>(t, t.iq3s, static_cast<index_t *>(i), load(b + 74), c, q, v);
    }
};

struct iq4_xs {
    // d | 8 times 2 high bits of scale | 8 nibbles of low ones | 8 times 32 nibbles; d (s - 32)
    static constexpr int bytes = 136;
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const int8_t * const (&q)[NC],
                                     const float * const (&)[NC], __m256 (&v)[NC]) {
        const __m256i nl = aligned(t.nl), nib = aligned(t.nib);
        __m256i       y[NC][8];
        Q4_LANE_UNROLL
        for (int j = 0; j < 8; ++j) {  // register j: the low (j even) or the high nibbles of 32 bytes
            const __m256i n = two_halves(b + 8 + 16 * (j / 2), b + 72 + 16 * (j / 2));
            const __m256i w = _mm256_shuffle_epi8(nl, _mm256_and_si256(j % 2 != 0 ? _mm256_srli_epi16(n, 4) : n, nib));
            const __m256i u = _mm256_abs_epi8(w);
            Q4_LANE_UNROLL
            for (int c = 0; c < NC; ++c) {
                y[c][j] = products_signed<P>(t, w, u, q[c] + 32 * j);
            }
        }
        const __m256i w  = _mm256_set1_epi32((int) (word_at(b) >> 16));
        const __m256i lo = _mm256_srlv_epi32(_mm256_set1_epi32((int) word_at(b + 4)), aligned(t.shift4));
        const __m256i hi = _mm256_slli_epi32(
            _mm256_and_si256(_mm256_srlv_epi32(w, aligned(t.shift2)), aligned(t.low2)), 4);
        const __m256i s  = _mm256_or_si256(_mm256_and_si256(lo, aligned(t.low4)), hi);
        const __m256  f  = _mm256_mul_ps(fp16_at(b), _mm256_cvtepi32_ps(_mm256_sub_epi32(s, aligned(t.bias))));
        Q4_LANE_UNROLL
        for (int c = 0; c < NC; ++c) {
            v[c] = _mm256_mul_ps(f, unit_sums<P, false>(t, y[c]));
        }
    }
};

struct q4_k {
    // d, dmin | 8 scales and 8 minima of 6 bits | 8 times 32 nibbles; d s q - dmin m
    static constexpr int bytes = 144;
    template <int P, int NC>
    static Q4_LANE_INLINE void value(const tables & t, const uint8_t * b, const int8_t * const (&q)[NC],
                                     const float * const (&sums)[NC], __m256 (&v)[NC]) {
        const __m256i nib = aligned(t.nib);
        __m256i       y[NC][8];
        Q4_LANE_UNROLL
        for (int j = 0; j < 8; ++j) {  // units 2 i and 2 i + 1: the low and the high nibbles of 32 bytes
            const int     at = 32 * (j / 4) + 16 * (j % 2);
            const __m256i n  = two_halves(b + 16 + at, b + 80 + at);
            const __m256i u  = _mm256_and_si256(j % 4 >= 2 ? _mm256_srli_epi16(n, 4) : n, nib);
            Q4_LANE_UNROLL
            for (int c = 0; c < NC; ++c) {
                y[c][j] = products_unsigned<P>(t, u, q[c] + 32 * j);
            }
        }
        // The first four scales and minima are six bits of a byte each, whose top two belong to the last four.
        const uint32_t a = word_at(b + 4), m = word_at(b + 8), n = word_at(b + 12);
        const uint64_t s8 = (a & 0x3f3f3f3fu) | (uint64_t) ((n & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u)) << 32;
        const uint64_t m8 = (m & 0x3f3f3f3fu) | (uint64_t) (((n >> 4) & 0x0f0f0f0fu) | ((m >> 2) & 0x30303030u)) << 32;
        const __m256   s  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) s8)));
        const __m256   mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) m8)));
        const __m256   f  = _mm256_mul_ps(fp16_at(b), s), o = _mm256_mul_ps(fp16_at(b + 2), mn);
        Q4_LANE_UNROLL
        for (int c = 0; c < NC; ++c) {
            v[c] = _mm256_fnmadd_ps(o, _mm256_load_ps(sums[c]), _mm256_mul_ps(f, unit_sums<P, true>(t, y[c])));
        }
    }
};

// ----------------------------------------------------------------------------------------------------------------
// rows

// the sum of the 16 lanes in the order of q4_sum16: e lanes 0 .. 7, o lanes 8 .. 15
Q4_LANE_INLINE float sum16(__m256 e, __m256 o) {
    const __m256 a = _mm256_add_ps(e, o);
    const __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
}

// y[c][r] = row r . x[c], for n rows of nb blocks, rb bytes apart, and NC inputs
template <class F, int P, int NC>
Q4_LANE_TARGET void rows(const tables & t, const uint8_t * w, uint64_t rb, int n, int nb, const codes * x,
                         float * const * y) {
    for (int r = 0; r < n; ++r, w += rb) {
        __m256 lane[NC][2];
        for (int c = 0; c < NC; ++c) {
            lane[c][0] = lane[c][1] = _mm256_setzero_ps();
        }
        for (int b = 0; b < nb; ++b) {
            const int8_t * q[NC];
            const float *  s[NC];
            __m256         v[NC];
            for (int c = 0; c < NC; ++c) {
                q[c] = x[c].q + (size_t) b * P * k_block;
                s[c] = x[c].s + 8 * b;
            }
            F::template value<P, NC>(t, w + F::bytes * b, q, s, v);
            for (int c = 0; c < NC; ++c) {
                lane[c][b & 1] = _mm256_fmadd_ps(_mm256_load_ps(x[c].d + 8 * b), v[c], lane[c][b & 1]);
            }
        }
        for (int c = 0; c < NC; ++c) {
            y[c][r] = sum16(lane[c][0], lane[c][1]);
        }
    }
}

using rows_fn = void (*)(const tables &, const uint8_t *, uint64_t, int, int, const codes *, float * const *);

struct rows_fns {
    rows_fn of[9];  // by the number of inputs: 1, 2, 3, 4 and 8
};
template <class F, int P> rows_fns rows_for() {
    return {{nullptr, rows<F, P, 1>, rows<F, P, 2>, rows<F, P, 3>, rows<F, P, 4>, nullptr, nullptr, nullptr,
             rows<F, P, 8>}};
}
constexpr int k_inputs = 8;  // of one call at most

int inputs_at_once(int left) {
    return left >= 8 ? 8 : std::min(left, 4);
}

rows_fns rows_of(uint32_t type, int prec) {
    switch (type) {
        case q4::T_IQ2_XS: return prec == 2 ? rows_for<iq2_xs, 2>() : rows_for<iq2_xs, 1>();
        case q4::T_IQ2_S: return prec == 2 ? rows_for<iq2_s, 2>() : rows_for<iq2_s, 1>();
        case q4::T_IQ3_XXS: return prec == 2 ? rows_for<iq3_xxs, 2>() : rows_for<iq3_xxs, 1>();
        case q4::T_IQ3_S: return prec == 2 ? rows_for<iq3_s, 2>() : rows_for<iq3_s, 1>();
        case q4::T_IQ4_XS: return prec == 2 ? rows_for<iq4_xs, 2>() : rows_for<iq4_xs, 1>();
        case q4::T_Q4_K: return prec == 2 ? rows_for<q4_k, 2>() : rows_for<q4_k, 1>();
        default: return rows_fns{};
    }
}

// ----------------------------------------------------------------------------------------------------------------
// silu(g) u

// q4x_silu of eight values from -80 to 80: the operations of q4x_expf and q4x_silu (q4_exact.h), one for one, without
// the branches for results that are no normal numbers
Q4_LANE_INLINE __m256 silu8(__m256 x) {
    const __m256 minus = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f), shift = _mm256_set1_ps(0x1.8p+23f);
    const __m256 y     = _mm256_xor_ps(x, minus);
    const __m256 fn    = _mm256_sub_ps(_mm256_fmadd_ps(y, _mm256_set1_ps(0x1.715476p+0f), shift), shift);
    const __m256 r_hi  = _mm256_fnmadd_ps(fn, _mm256_set1_ps(0x1.62e4p-1f), y);
    const __m256 q     = _mm256_mul_ps(fn, _mm256_set1_ps(0x1.7f7cp-20f));
    const __m256 r     = _mm256_sub_ps(r_hi, q);
    const __m256 bv    = _mm256_sub_ps(r, r_hi);
    const __m256 r_err = _mm256_add_ps(_mm256_sub_ps(r_hi, _mm256_sub_ps(r, bv)),
                                       _mm256_sub_ps(_mm256_xor_ps(q, minus), bv));
    __m256       c     = _mm256_set1_ps(0x1.6a236ep-10f);
    c                  = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.123a5ap-7f));
    c                  = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.5558f4p-5f));
    c                  = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.55549p-3f));
    c                  = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.fffffcp-2f));
    const __m256 r2    = _mm256_mul_ps(r, r);
    const __m256 s_hi  = _mm256_add_ps(one, r);
    const __m256 s_lo  = _mm256_add_ps(_mm256_sub_ps(one, s_hi), r);
    const __m256 lo0   = _mm256_fmadd_ps(fn, _mm256_set1_ps(-0x1.1cf79ap-36f), r_err);
    const __m256 lo    = _mm256_add_ps(_mm256_fmadd_ps(r2, c, lo0), s_lo);
    const __m256i n    = _mm256_slli_epi32(_mm256_cvtps_epi32(fn), 23);
    const __m256 e     = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(_mm256_add_ps(s_hi, lo)), n));
    return _mm256_div_ps(x, _mm256_add_ps(one, e));
}

Q4_LANE_TARGET void swiglu(const float * g, const float * u, int n, float * a) {  // a[i] = silu(g[i]) u[i]
    const __m256 no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), most = _mm256_set1_ps(80.0f);
    int          i       = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(g + i);
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(x, no_sign), most, _CMP_LE_OQ)) == 0xff) {
            _mm256_storeu_ps(a + i, _mm256_mul_ps(silu8(x), _mm256_loadu_ps(u + i)));
        } else {
            for (int k = i; k < i + 8; ++k) {
                a[k] = q4x_silu(g[k]) * u[k];
            }
        }
    }
    for (; i < n; ++i) {
        a[i] = q4x_silu(g[i]) * u[i];
    }
}

Q4_LANE_TARGET void add_weighted(const float * d, float w, int n, float * v) {  // v[i] = fma(w, d[i], v[i])
    const __m256 w8 = _mm256_set1_ps(w);
    int          i  = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_fmadd_ps(w8, _mm256_loadu_ps(d + i), _mm256_loadu_ps(v + i)));
    }
    for (; i < n; ++i) {
        v[i] = q4x_fma(w, d[i], v[i]);
    }
}

void relax() {
    _mm_pause();
}

#endif  // Q4_LANE_FAST

}  // namespace

std::string q4_lane_fast_check(const q4_lane_fast_layer & l, int prec) {
#if defined(Q4_LANE_FAST)
    if (!q4::cpu::runs_avx2(q4::cpu::features())) {
        return "this CPU has no AVX2";
    }
    if (prec != 1 && prec != 2) {
        return "precision " + num(prec);
    }
    for (const uint32_t type : {l.gu_type, l.down_type}) {
        if (rows_of(type, prec).of[1] == nullptr) {
            return "no kernel for experts of type " + num(type);
        }
    }
    if (l.n_embd <= 0 || l.n_ff <= 0 || l.n_embd % k_block != 0 || l.n_ff % k_block != 0) {
        return "experts of " + num(l.n_ff) + " by " + num(l.n_embd) + " are not whole blocks";
    }
    if (l.n_expert <= 0 || l.gate == nullptr || l.up == nullptr || l.down == nullptr) {
        return "no experts";
    }
    for (int32_t e = 0; e < l.n_expert; ++e) {
        if (l.gate[e] == nullptr || l.up[e] == nullptr || l.down[e] == nullptr) {
            return "expert " + num(e) + " is not in host memory";
        }
    }
    return std::string();
#else
    (void) l;
    (void) prec;
    return "not an x86-64 CPU";
#endif
}

#if defined(Q4_LANE_FAST)

struct q4_lane_fast::impl {
    static constexpr int up_rows = 16, down_rows = 16;  // a piece of work: so many gate and up rows, or down rows

    // The slots of a step that want the same expert: order[first .. first + n).
    struct alignas(64) group {
        std::atomic<int> left{0};   // pieces of its gate and up rows still to do
        std::atomic<int> ready{0};  // its down rows' inputs are rounded
        int32_t          expert = 0, first = 0, n = 0;
    };
    int32_t              n_embd, n_ff, slots;
    std::vector<uint8_t> room;
    float *              act = nullptr;  // [slots][n_ff] silu(gate) up
    struct part {                        // rounded rows: `each` bytes a row
        uint8_t * p    = nullptr;
        size_t    each = 0;
    } x, a;                              // [slots] the tokens', and the slots' own
    std::unique_ptr<group[]> groups;     // [slots at most] of the step, the largest first
    int32_t                  n_groups = 0;
    std::vector<int32_t>     order, count, place;

    static size_t row_bytes(int32_t n) {  // the codes at precision 2, the scales and the sums, 64-byte aligned each
        return 2 * (size_t) n + 2 * (((size_t) n / k_unit * sizeof(float) + 63) & ~(size_t) 63);
    }
    static int8_t * q_of(const part & r, int64_t i) {
        return reinterpret_cast<int8_t *>(r.p + (size_t) i * r.each);
    }
    static float * d_of(const part & r, int64_t i, int32_t n) {
        return reinterpret_cast<float *>(r.p + (size_t) i * r.each + 2 * (size_t) n);
    }
    static float * s_of(const part & r, int64_t i, int32_t n) {
        return d_of(r, i, n) + (((size_t) n / k_unit + 15) & ~(size_t) 15);
    }
    static codes codes_of(const part & r, int64_t i, int32_t n) {
        return {q_of(r, i), d_of(r, i, n), s_of(r, i, n)};
    }
    static void round_into(const part & r, int64_t i, const float * v, int32_t n, int prec) {
        (prec == 2 ? round_row<2> : round_row<1>)(v, n, q_of(r, i), d_of(r, i, n), s_of(r, i, n));
    }

    impl(int32_t embd, int32_t ff, int32_t most) : n_embd(embd), n_ff(ff), slots(most) {
        const size_t acts = ((size_t) ff * sizeof(float) + 63) & ~(size_t) 63;
        x.each            = row_bytes(embd);
        a.each            = row_bytes(ff);
        room.resize((size_t) most * (acts + x.each + a.each) + 64);
        uint8_t * p = room.data() + (64 - (uintptr_t) room.data() % 64) % 64;
        act         = reinterpret_cast<float *>(p);
        x.p         = p + (size_t) most * acts;
        a.p         = x.p + (size_t) most * x.each;
        groups.reset(new group[(size_t) most]);
        order.resize((size_t) most);
    }

    float * act_of(int64_t slot) const { return act + slot * (int64_t) (((size_t) n_ff + 15) & ~(size_t) 15); }

    // The step's slots by expert. Which slots are computed together changes no bit, only the time.
    void group_slots(const q4_lane_fast_step & s, int32_t n_expert, int n_up) {
        count.assign((size_t) n_expert, 0);
        for (int64_t i = 0; i < (int64_t) s.T * s.k; ++i) {
            ++count[(size_t) s.sel[i / s.k * s.ls + i % s.k]];
        }
        place.clear();
        for (int32_t e = 0; e < n_expert; ++e) {
            if (count[(size_t) e] > 0) {
                place.push_back(e);
            }
        }
        std::stable_sort(place.begin(), place.end(),
                         [&](int32_t p, int32_t q) { return count[(size_t) p] > count[(size_t) q]; });
        n_groups   = (int32_t) place.size();
        int32_t at = 0;
        for (int32_t g = 0; g < n_groups; ++g) {
            group & G = groups[(size_t) g];
            G.expert  = place[(size_t) g];
            G.first   = at;
            G.n       = count[(size_t) G.expert];
            G.left.store(n_up, std::memory_order_relaxed);
            G.ready.store(0, std::memory_order_relaxed);
            count[(size_t) G.expert] = at;  // from here on where the expert's next slot goes
            at += G.n;
        }
        for (int64_t i = 0; i < (int64_t) s.T * s.k; ++i) {
            order[(size_t) count[(size_t) s.sel[i / s.k * s.ls + i % s.k]]++] = (int32_t) i;
        }
    }
};

q4_lane_fast::q4_lane_fast(int32_t n_embd, int32_t n_ff, int32_t slots) : p_() {
    if (n_embd <= 0 || n_ff <= 0 || slots <= 0) {
        throw q4::error("q4_dev_lane_fast: no room for steps of " + num(slots) + " slots");
    }
    p_.reset(new impl(n_embd, n_ff, slots));
}
q4_lane_fast::~q4_lane_fast() = default;

void q4_lane_fast::run(const q4_lane_fast_layer & l, int prec, const q4_lane_fast_step & s, q4_lane_pool * pool) {
    impl & m = *p_;
    if (s.T <= 0 || s.k <= 0) {
        return;
    }
    const rows_fns gu_rows = rows_of(l.gu_type, prec), dn_rows = rows_of(l.down_type, prec);
    if (gu_rows.of[1] == nullptr || dn_rows.of[1] == nullptr || l.n_embd != m.n_embd || l.n_ff > m.n_ff ||
        (int64_t) s.T * s.k > m.slots) {
        throw q4::error("q4_dev_lane_fast: a step of " + num(s.T) + " x " + num(s.k) + " slots it has no room for");
    }
    for (int64_t t = 0; t < s.T; ++t) {
        for (int64_t j = 0; j < s.k; ++j) {
            const int32_t e = s.sel[t * s.ls + j];
            if (e < 0 || e >= l.n_expert) {
                throw q4::error("q4_dev_lane_fast: expert " + num(e) + " of " + num(l.n_expert));
            }
        }
    }
    const tables & tab     = the_tables();
    const uint64_t gu_rb   = q4::row_bytes(l.gu_type, l.n_embd), dn_rb = q4::row_bytes(l.down_type, l.n_ff);
    const int      n_up    = (l.n_ff + impl::up_rows - 1) / impl::up_rows;
    const int      n_down  = (l.n_embd + impl::down_rows - 1) / impl::down_rows;
    m.group_slots(s, l.n_expert, n_up);
    // The pieces of work: the inputs to round (one or two of them this thread rounds at once), then 16 gate and 16 up
    // rows of a group, then 16 down rows of every slot.
    const int64_t  n_round = pool != nullptr && pool->size() > 1 && s.T > 2 ? s.T : 0;
    const int64_t  n_gu    = (int64_t) m.n_groups * n_up, all = n_round + n_gu + n_down;
    if (n_round == 0) {
        for (int32_t t = 0; t < s.T; ++t) {
            impl::round_into(m.x, t, s.x + t * s.xs, l.n_embd, prec);
        }
    }
    std::atomic<int64_t> unrounded{n_round};

    const auto up = [&](int64_t i) {  // whoever does a group's last ones rounds the inputs of its down rows
        impl::group & g  = m.groups[(size_t) (i / n_up)];
        const int     r0 = (int) (i % n_up) * impl::up_rows, n = std::min(impl::up_rows, l.n_ff - r0);
        while (unrounded.load(std::memory_order_acquire) > 0) {
            relax();
        }
        for (int32_t c = 0; c < g.n;) {
            const int     nc   = inputs_at_once(g.n - c);
            const int32_t * at = &m.order[(size_t) (g.first + c)];
            codes         x[k_inputs];
            float         gate[k_inputs][impl::up_rows], ups[k_inputs][impl::up_rows], *gp[k_inputs], *upp[k_inputs];
            for (int k = 0; k < nc; ++k) {
                x[k]   = impl::codes_of(m.x, at[k] / s.k, l.n_embd);
                gp[k]  = gate[k];
                upp[k] = ups[k];
            }
            gu_rows.of[nc](tab, l.gate[g.expert] + (uint64_t) r0 * gu_rb, gu_rb, n, l.n_embd / k_block, x, gp);
            gu_rows.of[nc](tab, l.up[g.expert] + (uint64_t) r0 * gu_rb, gu_rb, n, l.n_embd / k_block, x, upp);
            for (int k = 0; k < nc; ++k) {
                swiglu(gate[k], ups[k], n, m.act_of(at[k]) + r0);
            }
            c += nc;
        }
        if (g.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int32_t c = 0; c < g.n; ++c) {
                const int32_t slot = m.order[(size_t) (g.first + c)];
                impl::round_into(m.a, slot, m.act_of(slot), l.n_ff, prec);
            }
            g.ready.store(1, std::memory_order_release);
        }
    };
    const auto down = [&](int64_t i) {  // 16 values of every token's sum, each in slot order
        static thread_local std::vector<float> d;  // [slots][down_rows]
        const int r0 = (int) i * impl::down_rows, n = std::min(impl::down_rows, l.n_embd - r0);
        if (d.size() < (size_t) s.T * (size_t) s.k * impl::down_rows) {
            d.resize((size_t) s.T * (size_t) s.k * impl::down_rows);
        }
        for (int32_t j = 0; j < m.n_groups; ++j) {
            impl::group & g = m.groups[(size_t) j];
            while (g.ready.load(std::memory_order_acquire) == 0) {
                relax();
            }
            for (int32_t c = 0; c < g.n;) {
                const int       nc = inputs_at_once(g.n - c);
                const int32_t * at = &m.order[(size_t) (g.first + c)];
                codes           x[k_inputs];
                float *         y[k_inputs];
                for (int k = 0; k < nc; ++k) {
                    x[k] = impl::codes_of(m.a, at[k], l.n_ff);
                    y[k] = d.data() + (size_t) at[k] * impl::down_rows;
                }
                dn_rows.of[nc](tab, l.down[g.expert] + (uint64_t) r0 * dn_rb, dn_rb, n, l.n_ff / k_block, x, y);
                c += nc;
            }
        }
        for (int64_t t = 0; t < s.T; ++t) {
            float v[impl::down_rows] = {};
            for (int64_t j = 0; j < s.k; ++j) {
                add_weighted(d.data() + (size_t) (t * s.k + j) * impl::down_rows, s.wts[t * s.lw + j], n, v);
            }
            std::memcpy(s.y + t * s.ys + r0, v, (size_t) n * sizeof(float));
        }
    };
    std::atomic<int64_t>               next{0};
    const std::function<void(int64_t)> work = [&](int64_t) {
        for (int64_t i = next.fetch_add(1, std::memory_order_relaxed); i < all;
             i         = next.fetch_add(1, std::memory_order_relaxed)) {
            if (i < n_round) {
                impl::round_into(m.x, i, s.x + i * s.xs, l.n_embd, prec);
                unrounded.fetch_sub(1, std::memory_order_release);
            } else if (i < n_round + n_gu) {
                up(i - n_round);
            } else {
                down(i - n_round - n_gu);
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->run(pool->size(), work);
    } else {
        work(0);
    }
}

void q4_lane_fast_swiglu(const float * g, const float * u, int n, float * a) {
    swiglu(g, u, n, a);
}

#else  // no kernels: q4_lane_fast_check says so

struct q4_lane_fast::impl {};
q4_lane_fast::q4_lane_fast(int32_t, int32_t, int32_t) {}
q4_lane_fast::~q4_lane_fast() = default;
void q4_lane_fast::run(const q4_lane_fast_layer &, int, const q4_lane_fast_step &, q4_lane_pool *) {
    throw q4::error("q4_dev_lane_fast: not an x86-64 CPU");
}
void q4_lane_fast_swiglu(const float * g, const float * u, int n, float * a) {
    for (int i = 0; i < n; ++i) {
        a[i] = q4x_silu(g[i]) * u[i];
    }
}

#endif
