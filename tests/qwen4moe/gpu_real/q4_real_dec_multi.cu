// Project Maya - qwen4moe
//
// Exercise the real CUDA multi-projection dispatcher directly, including the paths normally
// bypassed by the DP4A shortcut. A compute_61 PTX-only build also exercises the fallback on
// newer devices. Each launch starts with a fresh sentinel, including the generic reference.
//
// And the Q8_0 decode GEMV with 8-byte loads (gpu/q4k_dec_q8_wide.h, on Pascal) against the generic one, bit for bit
// at the model's sizes, with the time of both. The emulation tests it too (gpu/test_dec_q8_wide.cpp), but not its
// loads and its operation on bits, which are CUDA's own.
// And, in the same way, the shared expert's products of Q5_K weights with 16-byte loads (gpu/q4k_dec_q5_wide.h).
#include "q4k_dec_mm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

template <class T> struct device_buffer {
    T * ptr = nullptr;

    explicit device_buffer(size_t n) { Q4G_CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~device_buffer() { (void) cudaFree(ptr); }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

struct shape {
    const char * name;
    int          tokens, width, rows;
    bool         mixed, split_k;
};

// Built for the same targets as q4_gpu. Record which device pass survived image selection,
// even when the driver compiled older PTX for a newer GPU.
__global__ void image_arch(int * out) {
#if defined(__CUDA_ARCH__)
    *out = __CUDA_ARCH__ / 10;
#endif
}

void report_image() {
    device_buffer<int> d(1);
    image_arch<<<1, 1>>>(d.ptr);
    Q4G_CHECK(cudaGetLastError());
    int arch = 0;
    Q4G_CHECK(cudaMemcpy(&arch, d.ptr, sizeof(arch), cudaMemcpyDeviceToHost));
    int dev = 0;
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    Q4G_CHECK(cudaGetDevice(&dev));
    Q4G_CHECK(cudaGetDeviceProperties(&prop, dev));
    Q4G_CHECK(cudaFuncGetAttributes(&attr, image_arch));
    std::printf("device %d, compute %d, binary %d, PTX %d\n", 10 * prop.major + prop.minor, arch,
                attr.binaryVersion, attr.ptxVersion);
}

bool check_case(const shape & c) {
    const int    k = c.width, n = c.rows;
    const size_t elements = (size_t) n * c.tokens;
    const size_t stride   = (size_t) q4_i8g128_row_bytes(k);
    const size_t first    = c.mixed ? (size_t) k * sizeof(uint16_t) : stride;
    std::vector<float> x((size_t) k * c.tokens);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (float) (1 + i % 13) / 16.0f;
    }
    std::vector<uint8_t> weights((first + stride) * n);
    for (int j = 0; j < 2; ++j) {
        for (int r = 0; r < n; ++r) {
            uint8_t * row = weights.data() + (j == 0 ? first * r : first * n + stride * r);
            if (j == 0 && c.mixed) {
                for (int i = 0; i < k; ++i) {
                    const uint16_t bf = (uint16_t) (0x3f00 + (i + r) % 32);
                    std::memcpy(row + 2 * i, &bf, sizeof(bf));
                }
            } else {
                for (int i = 0; i < k; ++i) {
                    row[i] = (uint8_t) (1 + (i + r + j) % 7);
                }
                for (int g = 0; g < k / 128; ++g) {
                    const float scale = (float) (1 + (g + r + j) % 3) / 16.0f;
                    std::memcpy(row + k + g * sizeof(float), &scale, sizeof(scale));
                }
            }
        }
    }
    device_buffer<float>   dx(x.size()), dy(2 * elements);
    device_buffer<uint8_t> dw(weights.size());
    Q4G_CHECK(cudaMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    Q4G_CHECK(cudaMemcpy(dw.ptr, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    q4a_mm a[2]{};
    for (int j = 0; j < 2; ++j) {
        a[j].w.data      = dw.ptr + (j == 0 ? 0 : first * n);
        a[j].w.type      = j == 0 && c.mixed ? q4::T_BF16 : q4::T_I8G128;
        a[j].w.n_in      = k;
        a[j].w.n_out     = n;
        a[j].w.row_bytes = j == 0 ? first : stride;
        a[j].x           = dx.ptr;
        a[j].ldx         = k;
        a[j].y           = dy.ptr + j * elements;
        a[j].ldy         = n;
        a[j].T           = c.tokens;
    }
    const int rt = 2 * ((n + 7) / 8);
    device_buffer<float>    parts((size_t) rt * 8 * 16 * c.tokens);
    device_buffer<uint32_t> done(rt);
    Q4G_CHECK(cudaMemset(done.ptr, 0, rt * sizeof(uint32_t)));
    auto run = [&](int units) {
        std::vector<float> out(2 * elements);
        const size_t bytes = out.size() * sizeof(float);
        Q4G_CHECK(cudaMemset(dy.ptr, 0xff, bytes));  // NaN, even if both launches silently do nothing
        q4g_dec_mixed_v2_multi(nullptr, a, 2, units, c.split_k ? parts.ptr : nullptr,
                               c.split_k ? done.ptr : nullptr, c.split_k ? rt : 0);
        Q4G_CHECK(cudaMemcpy(out.data(), dy.ptr, bytes, cudaMemcpyDeviceToHost));
        return out;
    };
    // n_cu=0 forces the generic kernel. At 30 units the same shapes retain NT=256 and the
    // same G32 and reduction order, while entering each specialised branch on capable images.
    const auto ref = run(0);
    const auto got = run(30);
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i]) || ref[i] <= 0.0f || got[i] != ref[i]) {
            std::fprintf(stderr, "%s: projection %zu token %zu row %zu: generic %g, dispatch %g\n",
                         c.name, i / elements, i % elements / n, i % n, (double) ref[i], (double) got[i]);
            return false;
        }
    }
    std::printf("%s: all %zu values match\n", c.name, got.size());
    return true;
}

// one call in us: the best of the batches of a tenth of a second, in which the card also raises its clocks
double time_us(const q4a_mm & a, int groups) {
    using clock = std::chrono::steady_clock;
    constexpr int runs = 50;
    double        best = 1e9;
    for (const auto end = clock::now() + std::chrono::milliseconds(100); clock::now() < end;) {
        const auto start = clock::now();
        for (int i = 0; i < runs; ++i) {
            q4g_dec_mm(nullptr, a, 0, groups);
        }
        Q4G_CHECK(cudaDeviceSynchronize());
        const std::chrono::duration<double, std::micro> batch = clock::now() - start;
        best = std::min(best, batch.count() / runs);
    }
    return best;
}

bool check_wide(int n_in, int n_out) {
    constexpr int        T_max = 8, pad = 16;
    const uint64_t       rb    = q4::row_bytes(q4::T_Q8_0, n_in);
    uint64_t             state = 4711;
    std::vector<uint8_t> weights((size_t) (rb * (uint64_t) n_out));
    auto next = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (state >> 33);
    };
    for (size_t i = 0; i < weights.size(); i += 2) {  // the block factors, 16 bits each, are finite
        const uint16_t v = (uint16_t) (next() & (i % 34 != 0 ? 0xffffu : 0xbbffu));
        std::memcpy(&weights[i], &v, 2);
    }
    std::vector<float> x((size_t) T_max * n_in);
    for (float & v : x) {
        v = (float) ((int) (next() % 2001) - 1000) / 700.0f;
    }
    const int              ldy = n_out + pad;
    const size_t           bytes = (size_t) T_max * ldy * sizeof(float);
    device_buffer<uint8_t> dw(weights.size());
    device_buffer<float>   dx(x.size()), dy(bytes / sizeof(float)), dy2(bytes / sizeof(float));
    Q4G_CHECK(cudaMemcpy(dw.ptr, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    Q4G_CHECK(cudaMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    int            dev = 0;
    cudaDeviceProp prop{};
    Q4G_CHECK(cudaGetDevice(&dev));
    Q4G_CHECK(cudaGetDeviceProperties(&prop, dev));
    const int groups = 2 * prop.multiProcessorCount;
    q4a_mm    a{};
    a.w.data      = dw.ptr;
    a.w.type      = q4::T_Q8_0;
    a.w.n_in      = n_in;
    a.w.n_out     = n_out;
    a.w.row_bytes = rb;
    a.x           = dx.ptr;
    a.ldx         = n_in;
    a.y           = dy.ptr;
    a.ldy         = ldy;
    for (a.T = 1; a.T <= T_max; ++a.T) {
        for (const bool apart : {false, true}) {  // the hyper-connections' epilogue: silu, the last rows apart
            a.epi   = apart ? q4_epi_scale_silu_lo : q4_epi_none;
            a.alpha = apart ? 0.25f : 1.0f;
            a.n_lo  = apart ? n_out - 4 : 0;
            a.y2    = apart ? dy2.ptr : nullptr;
            a.ldy2  = ldy;
            std::vector<uint32_t> got[2];
            for (int wide = 0; wide < 2; ++wide) {
                Q4G_CHECK(cudaMemset(dy.ptr, 0xff, bytes));
                Q4G_CHECK(cudaMemset(dy2.ptr, 0xff, bytes));
                q4g_dec_mm(nullptr, a, 0, wide * groups);
                got[wide].resize(2 * bytes / 4);
                Q4G_CHECK(cudaMemcpy(got[wide].data(), dy.ptr, bytes, cudaMemcpyDeviceToHost));
                Q4G_CHECK(cudaMemcpy(got[wide].data() + bytes / 4, dy2.ptr, bytes, cudaMemcpyDeviceToHost));
            }
            size_t written = 0;
            for (size_t i = 0; i < got[0].size(); ++i) {
                written += got[0][i] != 0xffffffffu ? 1 : 0;
                if (got[1][i] != got[0][i]) {
                    std::fprintf(stderr, "Q8_0 %d x %d, T %d%s: value %zu: generic %08x, 8-byte loads %08x\n", n_in,
                                 n_out, a.T, apart ? ", silu" : "", i, got[0][i], got[1][i]);
                    return false;
                }
            }
            if (written != (size_t) a.T * n_out) {
                std::fprintf(stderr, "Q8_0 %d x %d, T %d: %zu values written\n", n_in, n_out, a.T, written);
                return false;
            }
        }
    }
    std::printf("Q8_0 %d x %d: the same bits for 1 to %d columns;", n_in, n_out, T_max);
    for (const int T : {1, 2, T_max}) {
        a.T = T;
        const double generic = time_us(a, 0), wide = time_us(a, groups);
        std::printf(" T %d: %.1f us, with 8-byte loads %.1f us%s", T, generic, wide, T == T_max ? "\n" : ";");
    }
    return true;
}

// the shared expert's gate and up with SwiGLU (pair) or its way down, Q5_K
bool check_shared(bool pair, int n_out) {
    const int            n_in = pair ? 2048 : 512;
    const uint64_t       rb   = q4::row_bytes(q4::T_Q5_K, n_in);
    std::vector<uint8_t> weights((size_t) (2 * rb * (uint64_t) n_out));
    uint64_t             state = 40961;
    auto next = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (state >> 33);
    };
    for (size_t i = 0; i < weights.size(); i += 2) {  // the two block factors are finite
        const uint16_t v = (uint16_t) (next() & (i % 176 >= 4 ? 0xffffu : 0xbbffu));
        std::memcpy(&weights[i], &v, 2);
    }
    std::vector<float> x((size_t) 2 * n_in);
    for (float & v : x) {
        v = (float) ((int) (next() % 2001) - 1000) / 700.0f;
    }
    device_buffer<uint8_t> dw(weights.size());
    device_buffer<float>   dx(x.size()), dy((size_t) 2 * n_out);
    Q4G_CHECK(cudaMemcpy(dw.ptr, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    Q4G_CHECK(cudaMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    int            dev = 0;
    cudaDeviceProp prop{};
    Q4G_CHECK(cudaGetDevice(&dev));
    Q4G_CHECK(cudaGetDeviceProperties(&prop, dev));
    q4a_mm a{};
    a.w.data      = dw.ptr;
    a.w.type      = q4::T_Q5_K;
    a.w.n_in      = n_in;
    a.w.n_out     = n_out;
    a.w.row_bytes = rb;
    a.x           = dx.ptr;
    a.ldx         = n_in;
    a.y           = dy.ptr;
    a.ldy         = n_out;
    for (a.T = 1; a.T <= 2; ++a.T) {
        q4a_mm up = a;
        up.w.data = dw.ptr + rb * (uint64_t) n_out;
        auto launch = [&](int groups) {
            if (pair) {
                q4g_shexp_gu_swiglu(nullptr, a, up, dy.ptr, 0, groups);
            } else {
                q4g_dec_mm(nullptr, a, 0, groups);
            }
        };
        std::vector<uint32_t> got[2];
        double                us[2];
        for (int wide = 0; wide < 2; ++wide) {
            const int groups = wide * 2 * prop.multiProcessorCount;
            got[wide].resize((size_t) 2 * n_out);
            Q4G_CHECK(cudaMemset(dy.ptr, 0xff, got[wide].size() * 4));
            launch(groups);
            Q4G_CHECK(cudaMemcpy(got[wide].data(), dy.ptr, got[wide].size() * 4, cudaMemcpyDeviceToHost));
            constexpr int runs  = 500;
            const auto    start = std::chrono::steady_clock::now();
            for (int i = 0; i < runs; ++i) {
                launch(groups);
            }
            Q4G_CHECK(cudaDeviceSynchronize());
            const auto end = std::chrono::steady_clock::now();
            us[wide]       = std::chrono::duration<double, std::micro>(end - start).count() / runs;
        }
        for (size_t i = 0; i < got[0].size(); ++i) {
            if (got[1][i] != got[0][i] || (i < (size_t) a.T * n_out) == (got[0][i] == 0xffffffffu)) {
                std::fprintf(stderr, "Q5_K %d x %d, T %d: value %zu: today's %08x, 16-byte loads %08x\n", n_in, n_out,
                             a.T, i, got[0][i], got[1][i]);
                return false;
            }
        }
        std::printf("Q5_K %s, %d rows, T %d: the same bits; %.1f us, with 16-byte loads %.1f us\n",
                    pair ? "gate and up" : "down", n_out, a.T, us[0], us[1]);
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
        report_image();
        const shape cases[] = {
            {"mixed MR2", 2, 2048, 1024, true, false},  // 128 + 64 blocks
            {"split K",   4, 8192,  128, false, true},  // G32=8, 32 row tiles with scratch
            {"I8 MR4",    2, 2048, 1024, false, false}, // 64 blocks >= 2 * 30
            {"I8 MR2",    8, 2048, 1024, false, false}, // TC=8 excludes MR4
        };
        bool ok = true;
        for (const auto & c : cases) {
            if (!check_case(c)) {
                ok = false;
            }
        }
        // the hyper-connections' down and inject, the recurrent layers' gate, and shapes between and beyond them
        ok = check_wide(8192, 260) && ok;
        ok = check_wide(4096, 64) && ok;
        ok = check_wide(2048, 1000) && ok;
        ok = check_wide(1024, 37) && ok;
        ok = check_shared(true, 512) && ok;
        ok = check_shared(false, 2048) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "CUDA multi-projection test failed: %s\n", e.what());
        return 1;
    }
}
