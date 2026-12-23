// Project Maya - qwen4moe
//
// q4g_moe_ram.cu - the CUDA / HIP / emulation entry points and launchers of the canonical routed-expert kernels that
// copy their rows into group-local memory first (gpu/q4k_moe_ram.h), for layers with experts outside VRAM.
//
//   void q4g_moe_up_ram(q4g_stream_t s, const q4a_moe & a);         in place of q4g_moe_up, the same bits
//   void q4g_moe_down_ram(q4g_stream_t s, const q4a_moe & a);       in place of q4g_moe_down, the same bits
//   void q4g_moe_ram_check();                                       at context creation (rule R4)
//
// A weight the kernels do not take (q4g_moe_up_ram_supported, q4g_moe_down_ram_supported) throws q4::error before
// anything is queued.

#include "q4k_moe_ram.h"

#include <string>

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_up_ram_entry(const q4a_moe a, const int np) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_up_ram<NT, TYPE>(q4_item(), lds, a, np);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_down_ram_entry(const q4a_moe a, const int np) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_down_ram<NT, TYPE>(q4_item(), lds, a, np);
}

void q4g_moe_up_ram(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    const q4_wdesc & w = q4a_moe_merged(a) ? a.gate_up : a.gate;
    if (!q4g_moe_up_ram_supported(a)) {
        throw q4::error("moe_up_ram: rows of " + std::to_string(w.row_bytes) + " bytes of type " +
                        std::to_string(w.type) + " do not fit the staging area (q4g_moe_up reads them in place)");
    }
    const int np = q4r_pieces(w);
    void (*k)(const q4a_moe, const int) = nullptr;
    switch (w.type) {
#define Q4_CASE(T) \
    case q4::T_##T: k = &q4k_moe_up_ram_entry<q4r_nt, q4::T_##T>; break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("moe_up_ram: no decoder for type " + std::to_string(w.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) ((a.n_ff + 15) / 16), (unsigned) a.k_il, (unsigned) a.T), dim3((unsigned) q4r_nt),
              q4r_lds(w, np), s, a, np);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_down_ram(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    if (!q4g_moe_down_ram_supported(a)) {
        throw q4::error("moe_down_ram: rows of " + std::to_string(a.down.row_bytes) + " bytes of type " +
                        std::to_string(a.down.type) +
                        " do not fit the staging area (q4g_moe_down reads them in place)");
    }
    const int np = q4r_pieces(a.down);
    void (*k)(const q4a_moe, const int) = nullptr;
    switch (a.down.type) {
#define Q4_CASE(T) \
    case q4::T_##T: k = &q4k_moe_down_ram_entry<q4r_nt, q4::T_##T>; break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("moe_down_ram: no decoder for type " + std::to_string(a.down.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) ((a.n_embd + 15) / 16), (unsigned) a.T, 1u), dim3((unsigned) q4r_nt),
              q4r_lds(a.down, np), s, a, np);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_ram_check() {
#define Q4_CASE(T)                                                                                         \
    q4g_check_kernel(&q4k_moe_up_ram_entry<q4r_nt, q4::T_##T>, q4r_nt, "q4k_moe_up_ram<256, " #T ">");     \
    q4g_check_kernel(&q4k_moe_down_ram_entry<q4r_nt, q4::T_##T>, q4r_nt, "q4k_moe_down_ram<256, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
}
