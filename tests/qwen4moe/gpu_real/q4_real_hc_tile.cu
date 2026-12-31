// Project Maya - qwen4moe
//
// The hyper-connection mixer by tiles (gpu/q4k_hc_tile.h) against the canonical one (gpu/q4k_hc.h) on the device, bit
// for bit: every type it takes at the model's size (four streams of 2048, a low rank of 256), for a decode step, a
// verify window and prompt chunks. And the prompts' mixer with 8-byte loads (gpu/q4k_hc_wide.h) against the canonical
// one, for prompt steps, and the one for a few tokens (gpu/q4k_hc_few.h). It prints the times, which is what the
// backend's choice rests on (q4g_backend.cu hc_up_mix): the results are the same.
#include "q4k_hc.h"
#include "q4k_hc_few.h"
#include "q4k_hc_tile.h"
#include "q4k_hc_wide.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

constexpr int E = 2048, hc = 4, R = 256, T_max = 33;

template <class T> struct device_buffer {
    T * ptr = nullptr;

    explicit device_buffer(const std::vector<T> & v) {
        Q4G_CHECK(cudaMalloc(&ptr, v.size() * sizeof(T)));
        Q4G_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~device_buffer() { (void) cudaFree(ptr); }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

uint64_t g_state = 4711;

uint32_t next() {
    g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (g_state >> 33);
}

std::vector<float> values(size_t n) {
    std::vector<float> v(n);
    for (float & x : v) {
        x = (float) ((int) (next() % 2001) - 1000) / 700.0f;
    }
    return v;
}

enum mixer { canonical, by_tiles, wide, few };

int g_groups = 0;  // two work-groups a multiprocessor, as the backend has

void launch(const q4a_hc_mix & a, mixer m) {
    if (m == by_tiles) {
        q4g_hc_up_mix_tile(nullptr, a);
    } else if (m == wide) {
        q4g_hc_up_mix_wide(nullptr, a);
    } else if (m == few) {
        q4g_hc_up_mix_few(nullptr, a, g_groups);
    } else {
        q4g_hc_up_mix(nullptr, a);
    }
}

double microseconds(const q4a_hc_mix & a, mixer m) {
    constexpr int n = 24;
    launch(a, m);
    Q4G_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        launch(a, m);
    }
    Q4G_CHECK(cudaDeviceSynchronize());
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / n;
}

bool check_type(uint32_t type, mixer m, const device_buffer<float> & xn, const device_buffer<float> & lo,
                const device_buffer<float> & out) {
    const uint64_t       rb = q4::row_bytes(type, R);
    const size_t         at = m == by_tiles ? 2 : 8;            // no 16-byte aligned start
    std::vector<uint8_t> weights((size_t) (rb * hc * E) + at);
    for (size_t i = 0; i + 2 <= weights.size(); i += 2) {      // the 16-bit scales are finite wherever they lie
        const uint16_t v = (uint16_t) (next() & 0xbbffu);
        std::memcpy(&weights[i], &v, 2);
    }
    const device_buffer<uint8_t> w(weights);
    const char * const name = m == wide ? "with 8-byte loads" : m == few ? "for a few" : "by tiles";
    std::printf("%-8s us canonical / by tiles%s%s:", q4::type_name(type), m == by_tiles ? "" : " / ",
                m == by_tiles ? "" : name);
    const std::vector<int> Ts = m == wide ? std::vector<int>{3, 5, 8, 9, 16, 22, T_max}
                              : m == few  ? std::vector<int>{1, 2, 3, 4, 6, 8}
                                          : std::vector<int>{1, 4, 22, T_max};
    for (const int T : Ts) {
        q4a_hc_mix a{};
        a.w_up.data      = w.ptr + at;
        a.w_up.type      = type;
        a.w_up.n_in      = R;
        a.w_up.n_out     = hc * E;
        a.w_up.row_bytes = rb;
        a.w_up.scale     = 1.0f;
        a.xn = xn.ptr;    a.ldx = hc * E;
        a.lo = lo.ptr;    a.ldl = R;
        a.mixed = out.ptr; a.ldm = E;
        a.T = T; a.hc = hc; a.n_embd = E;
        std::vector<float> got[2];
        for (int i = 0; i < 2; ++i) {
            Q4G_CHECK(cudaMemset(out.ptr, 0x5a, (size_t) T_max * E * sizeof(float)));
            launch(a, i == 0 ? canonical : m);
            got[i].resize((size_t) T_max * E);
            Q4G_CHECK(cudaMemcpy(got[i].data(), out.ptr, got[i].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < got[0].size(); ++i) {
            if (std::memcmp(&got[0][i], &got[1][i], sizeof(float)) != 0 &&
                !(std::isnan(got[0][i]) && std::isnan(got[1][i]))) {
                std::printf("\n");
                std::fprintf(stderr, "%s, T %d: token %zu element %zu: canonical %a, %s %a\n", q4::type_name(type), T,
                             i / E, i % E, (double) got[0][i], name, (double) got[1][i]);
                return false;
            }
        }
        std::printf("  T%d %.0f / %.0f", T, microseconds(a, canonical), microseconds(a, by_tiles));
        if (m != by_tiles) {
            std::printf(" / %.0f", microseconds(a, m));
        }
    }
    std::printf("\n");
    return true;
}

}  // namespace

int main() {
    try {
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !count)) {
            std::fprintf(stderr, "CUDA device unavailable\n");
            return 77;
        }
        Q4G_CHECK(status);
        const device_buffer<float> xn(values((size_t) T_max * hc * E)), lo(values((size_t) T_max * R)),
            out(values((size_t) T_max * E));
#define Q4_CASE(T) q4::T_##T,
        const uint32_t types[] = {Q4_HCT_TYPES(Q4_CASE)};
#undef Q4_CASE
        bool ok = true;
        for (const uint32_t type : types) {
            ok = check_type(type, by_tiles, xn, lo, out) && ok;
        }
#define Q4_CASE(T) ok = check_type(q4::T_##T, wide, xn, lo, out) && ok;
        Q4H_TYPES(Q4_CASE)
#undef Q4_CASE
        int            dev = 0;
        cudaDeviceProp prop{};
        Q4G_CHECK(cudaGetDevice(&dev));
        Q4G_CHECK(cudaGetDeviceProperties(&prop, dev));
        g_groups = 2 * prop.multiProcessorCount;
        ok       = check_type(q4::T_Q6_K, few, xn, lo, out) && ok;
        std::printf(ok ? "the same bits for every type\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
