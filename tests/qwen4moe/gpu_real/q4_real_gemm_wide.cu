// Project Maya - qwen4moe
//
// The prompt's products with 8-byte loads (gpu/q4k_gemm_wide.h) against the canonical ones (gpu/q4k_gemm.h) on the
// device, bit for bit, at the sizes of the real files, for prompt steps of 9 to 64 tokens. It prints the time of both,
// which is what the backend's choice rests on (q4g_backend.cu canonical_gemm): the results are the same.
#include "q4k_gemm.h"
#include "q4k_gemm_wide.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

void q4g_gemm(q4g_stream_t s, const q4a_mm & a);

namespace {

constexpr int T_max = 64;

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

void launch(const q4a_mm & a, bool wide) {
    wide ? q4g_gemm_wide(nullptr, a) : q4g_gemm(nullptr, a);
}

double microseconds(const q4a_mm & a, bool wide) {
    launch(a, wide);
    Q4G_CHECK(cudaDeviceSynchronize());
    double best = 1e30;
    for (int again = 0; again < 3; ++again) {
        constexpr int n  = 4;
        const auto    t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            launch(a, wide);
        }
        Q4G_CHECK(cudaDeviceSynchronize());
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / n;
        best           = t < best ? t : best;
    }
    return best;
}

bool check(const char * what, uint32_t type, int n_in, int n_out) {
    const uint64_t       rb = q4::row_bytes(type, n_in);
    std::vector<uint8_t> weights((size_t) (rb * (uint64_t) n_out));
    for (size_t i = 0; i + 2 <= weights.size(); i += 2) {  // the 16-bit scales are finite wherever they lie
        const uint16_t v = (uint16_t) (next() & 0xbbffu);
        std::memcpy(&weights[i], &v, 2);
    }
    std::vector<float> xh((size_t) T_max * (size_t) n_in);
    for (float & v : xh) {
        v = (float) ((int) (next() % 2001) - 1000) / 700.0f;
    }
    const device_buffer<uint8_t> w(weights);
    const device_buffer<float>   x(xh), y(std::vector<float>((size_t) T_max * (size_t) n_out));
    std::printf("%-34s %-5s %5d x %5d, us canonical / with 8-byte loads:", what, q4::type_name(type), n_in, n_out);
    for (const int T : {9, 16, 22, 32, T_max}) {
        q4a_mm a{};
        a.w.data = w.ptr, a.w.type = type, a.w.n_in = n_in, a.w.n_out = n_out, a.w.row_bytes = rb;
        a.x = x.ptr, a.ldx = n_in, a.y = y.ptr, a.ldy = n_out, a.T = T;
        if (!q4g_gemm_wide_supported(a)) {
            std::fprintf(stderr, "%s: refused\n", what);
            return false;
        }
        std::vector<float> got[2];
        for (const bool wide : {false, true}) {
            got[wide].resize((size_t) T_max * (size_t) n_out);
            Q4G_CHECK(cudaMemset(y.ptr, 0x5a, got[wide].size() * sizeof(float)));
            launch(a, wide);
            Q4G_CHECK(cudaMemcpy(got[wide].data(), y.ptr, got[wide].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < got[0].size(); ++i) {
            if (std::memcmp(&got[0][i], &got[1][i], sizeof(float)) != 0 &&
                !(std::isnan(got[0][i]) && std::isnan(got[1][i]))) {
                std::printf("\n");
                std::fprintf(stderr, "%s, T %d: token %zu row %zu: canonical %a, with 8-byte loads %a\n", what, T,
                             i / (size_t) n_out, i % (size_t) n_out, (double) got[0][i], (double) got[1][i]);
                return false;
            }
        }
        const double c = microseconds(a, false), n = microseconds(a, true);
        std::printf("  T%d %.0f / %.0f", T, c, n);
        if (T == 32) {
            std::printf(" (%.0f G products/s)", (double) n_in * n_out * T / n / 1e3);
        }
    }
    std::printf("\n");
    std::fflush(stdout);
    return true;
}

}  // namespace

int main() {
    try {
        int               count  = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !count)) {
            std::fprintf(stderr, "CUDA device unavailable\n");
            return 77;
        }
        Q4G_CHECK(status);
        bool ok = check("recurrent layers, q k v gate", q4::T_Q5_K, 2048, 12288);
        ok      = check("recurrent layers, output", q4::T_Q6_K, 4096, 2048) && ok;
        ok      = check("attention, q", q4::T_Q6_K, 2048, 8192) && ok;
        ok      = check("hyper-connections, down and inject", q4::T_Q8_0, 8192, 260) && ok;
        ok      = check("shared expert, gate", q4::T_Q8_0, 2048, 512) && ok;
        ok      = check("shared expert, down", q4::T_Q8_0, 512, 2048) && ok;
        ok      = check("router", q4::T_F32, 2048, 256) && ok;
        ok      = check("the drafter, token and state", q4::T_Q4_K, 4096, 2048) && ok;
        ok      = check("the drafter, down and inject", q4::T_Q4_K, 8192, 260) && ok;
        ok      = check("a BF16 matrix", q4::T_BF16, 2048, 2048) && ok;
        std::printf(ok ? "the same bits for every matrix\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
