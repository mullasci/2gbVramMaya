// Project Maya - qwen4moe
//
// gpu/q4g_moe_share.cu - CUDA / HIP / emulation entry points and launchers of the kernels that share a layer's routed
// experts with the host (gpu/q4k_moe_share.h).

#include "q4k_moe_share.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_share_send_entry(const q4a_moe_share a) {
    q4k_moe_share_send<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_share_join_entry(const q4a_moe_share a) {
    q4k_moe_share_join<NT>(q4_item(), a);
}

static void q4g_moe_share_args(const q4a_moe_share & a, const char * what) {
    const std::string why = q4a_moe_share_why(a);
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why);
    }
}

void q4g_moe_share_send(q4g_stream_t s, const q4a_moe_share & a) {
    q4g_moe_share_args(a, "moe_share_send");
    Q4_LAUNCH(q4k_moe_share_send_entry<q4k_moe_share_nt>, dim3(1u), dim3((unsigned) q4k_moe_share_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_share_join(q4g_stream_t s, const q4a_moe_share & a) {
    q4g_moe_share_args(a, "moe_share_join");
    const int n = a.T * (a.n_embd / 4);
    Q4_LAUNCH(q4k_moe_share_join_entry<q4k_moe_share_nt>,
              dim3((unsigned) ((n + q4k_moe_share_nt - 1) / q4k_moe_share_nt)), dim3((unsigned) q4k_moe_share_nt), 0, s,
              a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_share_check() {
    q4g_check_kernel(&q4k_moe_share_send_entry<q4k_moe_share_nt>, q4k_moe_share_nt, "q4k_moe_share_send<256>");
    q4g_check_kernel(&q4k_moe_share_join_entry<q4k_moe_share_nt>, q4k_moe_share_nt, "q4k_moe_share_join<256>");
}
