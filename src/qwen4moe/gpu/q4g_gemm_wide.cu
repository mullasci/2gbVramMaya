// Project Maya - qwen4moe
//
// gpu/q4g_gemm_wide.cu - CUDA / HIP / emulation entry points and launchers of the prompt kernels with 8-byte loads: the
// canonical GEMM (gpu/q4k_gemm_wide.h) and the hyper-connection stream mixer (gpu/q4k_hc_wide.h). They are not in
// q4g_gemm.cu and q4g_hc.cu because a build for Pascal compiles those for other loads than suit these kernels (-dlcm,
// cmake/qwen4moe.cmake).

#include "q4k_gemm_wide.h"
#include "q4k_hc_wide.h"

#include <string>

// (the compiler must not take so many registers that the work-groups do not fit a multiprocessor)
template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT, q4m_segment<TYPE>::groups) q4k_gemm_wide_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_wide<NT, TYPE>(q4_item(), lds, a);
}

void q4g_gemm_wide(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_wide");
    if (!q4g_gemm_wide_supported(a)) {
        throw q4::error("q4g_gemm_wide: a launch it does not take (type " + std::to_string(a.w.type) + ", " +
                        std::to_string(a.w.n_in) + " x " + std::to_string(a.w.n_out) + ")");
    }
    void (*k)(const q4a_mm) = nullptr;
    switch (a.w.type) {
#define Q4_CASE(T)                                   \
    case q4::T_##T:                                  \
        k = &q4k_gemm_wide_entry<q4m_nt, q4::T_##T>; \
        break;
        Q4M_TYPES(Q4_CASE)
#undef Q4_CASE
        default:
            break;
    }
    Q4_LAUNCH(k,
              dim3((unsigned) ((a.w.n_out + q4m_block - 1) / q4m_block), (unsigned) ((a.T + q4m_cols - 1) / q4m_cols)),
              dim3((unsigned) q4m_nt), q4m_lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT, q4m_segment<TYPE>::groups) q4k_hc_up_mix_wide_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_wide<NT, TYPE>(q4_item(), lds, a);
}

void q4g_hc_up_mix_wide(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    if (!q4g_hc_up_mix_wide_supported(a)) {
        throw q4::error("hc_up_mix_wide: a launch it does not take (type " + std::to_string(a.w_up.type) + ", " +
                        std::to_string(a.hc) + " streams of " + std::to_string(a.n_embd) + ", rank " +
                        std::to_string(a.w_up.n_in) + ")");
    }
    void (*k)(const q4a_hc_mix) = nullptr;
    switch (a.w_up.type) {
#define Q4_CASE(T)                                        \
    case q4::T_##T:                                       \
        k = &q4k_hc_up_mix_wide_entry<q4h_nt, q4::T_##T>; \
        break;
        Q4H_TYPES(Q4_CASE)
#undef Q4_CASE
        default:
            break;
    }
    Q4_LAUNCH(k, dim3((unsigned) (a.n_embd / q4h_block), (unsigned) ((a.T + q4m_cols - 1) / q4m_cols)),
              dim3((unsigned) q4h_nt), q4h_lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemm_wide_check() {
#define Q4_CHECK(T) \
    q4g_check_kernel(&q4k_gemm_wide_entry<q4m_nt, q4::T_##T>, q4m_nt, "q4k_gemm_wide<128, " #T ">");
    Q4M_TYPES(Q4_CHECK)
#undef Q4_CHECK
#define Q4_CHECK(T) \
    q4g_check_kernel(&q4k_hc_up_mix_wide_entry<q4h_nt, q4::T_##T>, q4h_nt, "q4k_hc_up_mix_wide<128, " #T ">");
    Q4H_TYPES(Q4_CHECK)
#undef Q4_CHECK
}
