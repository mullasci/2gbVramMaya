// Project Maya - qwen4moe
//
// The faster bodies of the exact GEMV against those whose bits they give (gpu/q4k_gemvx.h), on the device, bit for bit,
// for 1 to 8 columns, a plain and a scaled store, the columns past T untouched:
//   - the tiled one (gpu/q4g_gemvx.cu, q4k_gemvx_tiled_entry), both types and both row lengths it is built for. The
//     backend takes it where the device has the shared memory for it (q4g_backend.cu tiled_gemvx); the emulation has no
//     such body, so this runs on a CUDA device only;
//   - Q6_K with 8-byte loads and Q5_K with 16-byte ones (gpu/q4k_gemvx_wide.h, on Pascal), which print the time of
//     both. The emulation tests them too (gpu/test_gemvx.cpp q6k_wide, q5k_wide), but not their loads and shifts,
//     which are CUDA's own.
#include "q4k_gemvx.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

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

struct shape {
    uint32_t type;
    int      n_in, n_out;
};

uint64_t g_state = 4711;

uint32_t next() {
    g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (g_state >> 33);
}

bool check_shape(const shape & s, bool wide) {
    constexpr int        T_max = 8, pad = 16;
    const uint64_t       rb    = q4::row_bytes(s.type, s.n_in);
    std::vector<uint8_t> weights((size_t) (rb * (uint64_t) s.n_out));
    const bool q6k = s.type == q4::T_Q6_K;
    for (size_t i = 0; i + 2 <= weights.size(); i += 2) {  // the 16-bit scales are finite wherever they lie
        const uint16_t v = (uint16_t) (next() & (q6k && i % 210 != 208 ? 0xffffu : 0xbbffu));
        std::memcpy(&weights[i], &v, 2);
    }
    std::vector<float> x((size_t) T_max * s.n_in);
    for (float & v : x) {
        v = (float) ((int) (next() % 2001) - 1000) / 700.0f;
    }
    const int                    ldy = s.n_out + pad;
    const device_buffer<uint8_t> dw(weights);
    const device_buffer<float>   dx(x), dy(std::vector<float>((size_t) T_max * ldy, 0.0f));
    const size_t                 bytes = (size_t) T_max * ldy * sizeof(float);
    for (int T = 1; T <= T_max; ++T) {
        for (const bool scaled : {false, true}) {
            std::vector<uint32_t> got[2];
            for (int tiled = 0; tiled < 2; ++tiled) {
                q4a_mm a{};
                a.w.data      = dw.ptr;
                a.w.type      = s.type;
                a.w.n_in      = s.n_in;
                a.w.n_out     = s.n_out;
                a.w.row_bytes = rb;
                a.x           = dx.ptr;
                a.ldx         = s.n_in;
                a.y           = dy.ptr;
                a.ldy         = ldy;
                a.T           = T;
                a.epi         = scaled ? q4_epi_scale : q4_epi_none;
                a.alpha       = scaled ? 0.3f : 1.0f;
                Q4G_CHECK(cudaMemset(dy.ptr, 0xff, bytes));
                q4g_gemv_exact(nullptr, a, 0, 0, tiled != 0 && !wide, 0, tiled != 0 && wide);
                got[tiled].resize(bytes / 4);
                Q4G_CHECK(cudaMemcpy(got[tiled].data(), dy.ptr, bytes, cudaMemcpyDeviceToHost));
            }
            for (size_t i = 0; i < got[0].size(); ++i) {
                const bool written = i / ldy < (size_t) T && i % ldy < (size_t) s.n_out;
                if (got[1][i] != got[0][i] || written == (got[0][i] == 0xffffffffu)) {
                    std::fprintf(stderr, "%s %d x %d, T %d%s: column %zu row %zu: today's %08x, faster %08x\n",
                                 q4::type_name(s.type), s.n_in, s.n_out, T, scaled ? ", scaled" : "", i / ldy, i % ldy,
                                 got[0][i], got[1][i]);
                    return false;
                }
            }
        }
    }
    std::printf("%s %d x %d: the same bits for 1 to %d columns\n", q4::type_name(s.type), s.n_in, s.n_out, T_max);
    if (wide) {
        q4a_mm a{};
        a.w.data      = dw.ptr;
        a.w.type      = s.type;
        a.w.n_in      = s.n_in;
        a.w.n_out     = s.n_out;
        a.w.row_bytes = rb;
        a.x           = dx.ptr;
        a.ldx         = s.n_in;
        a.y           = dy.ptr;
        a.ldy         = ldy;
        for (a.T = 1; a.T <= 2; ++a.T) {
            double us[2];
            for (int k = 0; k < 2; ++k) {
                constexpr int runs = 100;
                q4g_gemv_exact(nullptr, a, 0, 0, false, 0, k != 0);
                Q4G_CHECK(cudaDeviceSynchronize());
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < runs; ++i) {
                    q4g_gemv_exact(nullptr, a, 0, 0, false, 0, k != 0);
                }
                Q4G_CHECK(cudaDeviceSynchronize());
                const auto end = std::chrono::steady_clock::now();
                us[k]          = std::chrono::duration<double, std::micro>(end - start).count() / runs;
            }
            std::printf("  T %d: %.1f us, with wide loads %.1f us\n", a.T, us[0], us[1]);
        }
    }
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
        bool ok = true;
        for (const uint32_t type : {q4::T_Q5_K, q4::T_IQ4_XS}) {
            ok = check_shape({type, 2048, 4096}, false) && ok;
            ok = check_shape({type, 4096, 2048}, false) && ok;
        }
        ok = check_shape({q4::T_Q5_K, 2048, 12288}, true) && ok;
        for (const int n_in : {1024, 2048, 4096, 8192}) {
            ok = check_shape({q4::T_Q6_K, n_in, 2048}, true) && ok;
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
