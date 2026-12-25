// Project Maya - qwen4moe
//
// q4a_moe_share.h - the arguments of the two kernels with which a card and the host compute the routed experts of a
// layer together (gpu/q4k_moe_share.h; the host's side: q4_dev_moe_share.h). For each of T inputs the host takes the
// slots 0 .. m - 1 and the card the slots m .. k_il - 1. Plain structs: no device code, no vendor header.

#pragma once

#include <cstdint>
#include <string>

constexpr int32_t q4a_moe_share_most = 4096;  // inputs of a launch

struct q4a_moe_share {
    int32_t T = 0, n_embd = 0;
    int32_t k0 = 0, k_il = 0;  // the slots an input has in sel and wts, and those of them that are summed
    int32_t m  = 0;            // the host's (1 .. k_il)

    // on the card
    const int32_t * sel   = nullptr;                    // [T][k0] the experts, in slot order
    const float *   wts   = nullptr;                    // [T][k0] their weights
    const float *   cur   = nullptr;  int32_t ldx = 0;  // [T][ldx] the layer's input rows
    const float *   rows  = nullptr;                    // [T][k_il - m][n_embd] the down rows of the card's slots
    const float *   sh    = nullptr;  int32_t ldh = 0;  // [T][ldh] the shared expert's rows; nullptr: none
    float *         out   = nullptr;  int32_t ldo = 0;  // [T][ldo] the layer's output rows
    uint32_t *      count = nullptr;                    // how often this layer was sent; send adds one, join reads it

    // in host memory, which the card reads and writes in place
    int32_t *        h_sel   = nullptr;  // send: [T][k0] sel
    float *          h_wts   = nullptr;  // send: [T][k0] wts
    float *          h_x     = nullptr;  // send: [T][n_embd] the input rows
    uint32_t *       h_ready = nullptr;  // send: the count, once those three are there
    const float *    h_sum   = nullptr;  // the host: [T][n_embd] sum over its slots of weight times down row
    const uint32_t * h_done  = nullptr;  // the host: the count, once h_sum is there
};

// Empty when a launch may use these arguments, else why not.
inline std::string q4a_moe_share_why(const q4a_moe_share & a) {
    auto off = [](const void * p) { return p == nullptr || ((uintptr_t) p & 15u) != 0u; };
    if (a.T < 1 || a.T > q4a_moe_share_most || a.n_embd < 4 || a.n_embd % 4 != 0) {
        return std::to_string(a.T) + " inputs of " + std::to_string(a.n_embd) + " values";
    }
    if (a.k_il < 1 || a.k0 < a.k_il || a.m < 1 || a.m > a.k_il) {
        return std::to_string(a.m) + " of " + std::to_string(a.k_il) + " slots on the host, " + std::to_string(a.k0) +
               " an input";
    }
    if (a.sel == nullptr || a.wts == nullptr || a.count == nullptr || a.h_sel == nullptr || a.h_wts == nullptr ||
        a.h_ready == nullptr || a.h_done == nullptr) {
        return "a missing buffer";
    }
    if (off(a.cur) || off(a.out) || off(a.h_x) || off(a.h_sum) || (a.m < a.k_il && off(a.rows)) ||
        (a.sh != nullptr && off(a.sh)) || a.ldx < a.n_embd || a.ldo < a.n_embd || a.ldx % 4 != 0 || a.ldo % 4 != 0 ||
        (a.sh != nullptr && (a.ldh < a.n_embd || a.ldh % 4 != 0))) {
        return "rows that are missing, not 16-byte aligned or too close together";
    }
    return std::string();
}
