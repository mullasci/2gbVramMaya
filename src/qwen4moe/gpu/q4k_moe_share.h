// Project Maya - qwen4moe
//
// gpu/q4k_moe_share.h - a layer's routed experts computed by the card and the host at the same time: the hand-over and
// the sum (gpu/q4a_moe_share.h; docs/qwen4moe/GPU_DESIGN.md 6.2).
//
//   q4k_moe_share_send<NT>   grid (1): the chosen experts, their weights and the input rows into host memory, then the
//                            flag the host waits for
//   q4k_moe_share_join<NT>   grid (ceil(T n_embd / (4 NT))): waits for the host's flag, then
//                            out[t][r] = v + sh[t][r] with v the host's sum over the slots 0 .. m - 1 and after that
//                            v = fma(wts[t][j], rows[t][j - m][r], v) for the slots j = m .. k_il - 1
//
// Between the two the card computes its own slots and the shared expert, and then waits. So a decode step stays one
// queue of kernels, or one captured graph, that never returns to the host for its next launch. The sum is the one
// q4k_moevf_down makes over all slots, in the same order, so the bits do not depend on m.
//
// The flags are counts: send adds one to the layer's count on the card and writes it to h_ready, the host writes the
// same number to h_done, and join waits until that has come. Each word has one writer and nothing is reset while the
// card runs, so what a former step left there cannot be taken for this step's. A host that gives a step up goes one
// further than it answered (q4_moe_share::abort): a join lets itself go for any number from its own on, since the card
// may not have read the last answer yet.

#pragma once

#include "q4_gpu.h"
#include "q4a_moe_share.h"
#include "q4k_gemvf.h"  // q4f_ld16, q4f_st16

#include <cstdint>

constexpr int q4k_moe_share_nt = 256;

// what this thread wrote so far is in host memory before what it writes from now on
Q4_DEV void q4k_host_fence() {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    __threadfence_system();
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");  // the whole system
#elif defined(Q4_GPU_EMU)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

Q4_DEV void q4k_host_store(uint32_t * p, uint32_t v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p), "r"(v));
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(Q4_GPU_EMU)
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#else
    *(volatile uint32_t *) p = v;
#endif
}

// (Written out for CUDA: below compute capability 7.0 the compiler drops repeated ld.global.cv loads of one address,
// and with them the loop that waits. ld.volatile stays.)
Q4_DEV uint32_t q4k_host_load(const uint32_t * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(Q4_GPU_EMU)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    return *(const volatile uint32_t *) p;
#endif
}

template <int NT> Q4_DEV void q4k_moe_share_send(const q4_item & it, const q4a_moe_share & a) {
    const int n4 = a.n_embd / 4;  // 16 bytes at a time
    for (int i = it.tid(); i < a.T * n4; i += NT) {
        const int t = i / n4, c = i - t * n4;
        q4f_st16(a.h_x + (int64_t) t * a.n_embd + 4 * c, q4f_ld16(a.cur + (int64_t) t * a.ldx + 4 * c));
    }
    for (int i = it.tid(); i < a.T * a.k0; i += NT) {
        a.h_sel[i] = a.sel[i];
        a.h_wts[i] = a.wts[i];
    }
    q4k_host_fence();
    q4_sync(it);
    if (it.tid() == 0) {
        const uint32_t n = *a.count + 1u;
        *a.count         = n;
        q4k_host_store(a.h_ready, n);
    }
}

template <int NT> Q4_DEV void q4k_moe_share_join(const q4_item & it, const q4a_moe_share & a) {
    if (it.tid() == 0) {
        const uint32_t n = *a.count;
        while ((int32_t) (q4k_host_load(a.h_done) - n) < 0) {
#if defined(Q4_GPU_EMU)
            std::this_thread::yield();
#endif
        }
    }
    q4_sync(it);
    const int n4 = a.n_embd / 4, i = NT * it.bx() + it.tid();
    if (i >= a.T * n4) {
        return;
    }
    const int    t = i / n4, r = 4 * (i - t * n4), own = a.k_il - a.m;
    const q4f_w4 h = q4f_ld16(a.h_sum + (int64_t) t * a.n_embd + r);
    float        v[4];
    Q4_UNROLL
    for (int e = 0; e < 4; ++e) {
        v[e] = q4_as_f32(h.v[e]);
    }
    for (int j = 0; j < own; ++j) {
        const q4f_w4 d = q4f_ld16(a.rows + (int64_t) (t * own + j) * a.n_embd + r);
        const float  w = a.wts[(int64_t) t * a.k0 + a.m + j];
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            v[e] = q4_fma(w, q4_as_f32(d.v[e]), v[e]);
        }
    }
    if (a.sh != nullptr) {
        const q4f_w4 s = q4f_ld16(a.sh + (int64_t) t * a.ldh + r);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            v[e] = v[e] + q4_as_f32(s.v[e]);
        }
    }
    q4f_w4 o;
    Q4_UNROLL
    for (int e = 0; e < 4; ++e) {
        o.v[e] = q4_as_u32(v[e]);
    }
    q4f_st16(a.out + (int64_t) t * a.ldo + r, o);
}

// the launchers (gpu/q4g_moe_share.cu); arguments q4a_moe_share_why refuses throw q4::error before anything is queued
void q4g_moe_share_send(q4g_stream_t s, const q4a_moe_share & a);
void q4g_moe_share_join(q4g_stream_t s, const q4a_moe_share & a);
void q4g_moe_share_check();  // at context creation (rule R4)
