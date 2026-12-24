// Project Maya - qwen4moe
//
// q4_dev_lane_fast.h - GGUF routed experts on the host, in the arithmetic of the card's fast passes (gpu/q4k_gemvf.h),
// so that it does not matter for a single bit which side computes an expert (docs/qwen4moe/GPU_DESIGN.md 6.2).
//
// Without --repeatable, for up to 8 inputs, the card computes a quantized routed expert with exact integer products:
//   1. An input row is rounded in blocks of 32 values (q4k_quantf): m = max |x|, h = rint(x * (127 / m)), and at
//      precision 2 also l = rint((x * (127 / m) - h) * 254). The code of a value is q = h, or 254 h + l; the block's
//      scale is d = m / 127, or m / 32258; its code sum is s.
//   2. A weight row's product with it (q4f_unit_dot, q4k_moevf_body): for each block of 32 the sums of weight code
//      times q, one per scale of the weight's format, are exact in int32; v = c0 * (float) i0, for a second scale
//      v = fma(c1, (float) i1, v), for a format with an offset v = fma(offset, s, v). Block b belongs to lane b % 16
//      of 16, acc = fma(d, v, acc), and the lanes are added in the order of q4_sum16.
//   3. a_i = silu(gate_i . x) * (up_i . x) with q4x_silu; the down rows' products with a, rounded as in 1.; and the sum
//      over a token's experts in slot order, v = fma(weight_j, d_j, v) from +0.
// This lane does the same with AVX2, for the formats and widths q4_lane_fast_check accepts. q4_dev_lane.h is its
// counterpart in the canonical arithmetic (--repeatable).
//
// Host code (q4_core), C++17. No device type appears here.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

class q4_lane_pool;  // q4_dev_lane_fitq.h

// The routed experts of one MoE layer as they lie in host memory: per expert the address of its first gate, up and down
// row, the rows one after the other as in the file. Gate and up have one type.
struct q4_lane_fast_layer {
    uint32_t                gu_type   = 0, down_type = 0;
    int32_t                 n_embd    = 0, n_ff = 0, n_expert = 0;
    const uint8_t * const * gate      = nullptr;  // [n_expert]: n_ff rows of n_embd values
    const uint8_t * const * up        = nullptr;  // [n_expert]: n_ff rows of n_embd values
    const uint8_t * const * down      = nullptr;  // [n_expert]: n_embd rows of n_ff values
};

// What a step asks of a layer: for each of T tokens the sum over its slots 0 .. k - 1.
struct q4_lane_fast_step {
    int32_t         T = 0, k = 0;
    const float *   x   = nullptr;  int64_t xs = 0;  // [T][xs]: the input rows, n_embd values each
    const int32_t * sel = nullptr;  int64_t ls = 0;  // [T][ls]: the experts, in slot order
    const float *   wts = nullptr;  int64_t lw = 0;  // [T][lw]: their weights
    float *         y   = nullptr;  int64_t ys = 0;  // [T][ys]: the sums, n_embd values each
};

// Empty when this CPU computes the layer's experts at precision `prec` (1 or 2: q4k_quantf's), else why not.
std::string q4_lane_fast_check(const q4_lane_fast_layer & l, int prec);

class q4_lane_fast {
  public:
    // room for steps of up to `slots` (token, expert) pairs of these widths
    q4_lane_fast(int32_t n_embd, int32_t n_ff, int32_t slots);
    ~q4_lane_fast();
    q4_lane_fast(const q4_lane_fast &)             = delete;
    q4_lane_fast & operator=(const q4_lane_fast &) = delete;

    // The layer must have passed q4_lane_fast_check. An output value is one thread's work in a fixed order, so the pool
    // (or none) changes no bit. Throws q4::error for a step larger than the room or an expert id out of range.
    void run(const q4_lane_fast_layer & l, int prec, const q4_lane_fast_step & s, q4_lane_pool * pool);

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// a[i] = silu(g[i]) * u[i] with the bits of q4x_silu, as the lane computes it between the two products, for the tests.
// Needs what q4_lane_fast_check asks of the CPU.
void q4_lane_fast_swiglu(const float * g, const float * u, int n, float * a);
