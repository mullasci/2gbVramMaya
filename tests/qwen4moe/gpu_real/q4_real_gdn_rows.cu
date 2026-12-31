// Project Maya - qwen4moe
//
// The recurrent layers' scan and output a row of the state at a time (gpu/q4k_gdn_fast.h, q4k_gdn_scan_out_rows, on
// Pascal) against the kernel that loads a head at once, on the device, bit for bit: the real model's shape (16 key
// heads, 32 value heads of 128), one token and two, alone and as a verify window that notes its drafts' changes. It
// prints the times of a layer's step, which is what the backend's choice rests on. The emulation tests the kernel too
// (gpu/test_gdn.cpp gdn_rows), but not the card's exp and sigmoid, nor its 16-byte loads and stores.
#include "q4k_gdn_fast.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

constexpr int Hk = 16, Hv = 32, S = 128, dc = 4, T_max = 2, cd = (2 * Hk + Hv) * S, vd = Hv * S, ld = cd + vd;

template <class T> struct device_buffer {
    T * ptr = nullptr;

    explicit device_buffer(const std::vector<T> & v) {
        Q4G_CHECK(cudaMalloc(&ptr, v.size() * sizeof(T)));
        put(v);
    }
    ~device_buffer() { (void) cudaFree(ptr); }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    void put(const std::vector<T> & v) {
        Q4G_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<uint32_t> bits(size_t n) const {
        std::vector<uint32_t> r(n * sizeof(T) / 4);
        Q4G_CHECK(cudaMemcpy(r.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return r;
    }
};

uint64_t g_state = 4711;

std::vector<float> values(size_t n, float from, float to) {
    std::vector<float> v(n);
    for (float & x : v) {
        g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
        x       = from + (to - from) * (float) ((g_state >> 33) % 100003) / 100003.0f;
    }
    return v;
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
        // a slot: [conv window | state]; a snapshot of the window: [conv window | notes]
        const size_t             conv_n = (size_t) cd * (dc - 1), ssm_n = (size_t) Hv * S * S, slot_n = conv_n + ssm_n;
        const size_t             note_n = (size_t) q4a_gdn_log_floats(Hk, Hv, S);
        const size_t             win_n  = (conv_n + note_n + 63) / 64 * 64;
        const std::vector<float> slot0 = values(slot_n, -1.0f, 1.0f), none(win_n * T_max, 0.0f);
        device_buffer<float>     slot(slot0), win(none), qkvz(values((size_t) T_max * ld, -2.0f, 2.0f)),
            ba(values((size_t) T_max * 2 * Hv, -2.0f, 2.0f)), conv_w(values((size_t) cd * dc, -0.6f, 0.6f)),
            dt(values(Hv, -1.0f, 1.0f)), aa(values(Hv, -2.0f, -0.2f)), norm(values(S, 0.5f, 1.5f)),
            x(std::vector<float>((size_t) T_max * cd)), beta(std::vector<float>((size_t) T_max * Hv)),
            gg(std::vector<float>((size_t) T_max * Hv)), o(std::vector<float>((size_t) T_max * vd)),
            y(std::vector<float>((size_t) T_max * vd));
        device_buffer<q4_step> rec(std::vector<q4_step>(1));
        q4a_gdn                a{};
        a.seq     = q4a_seq{rec.ptr, reinterpret_cast<uint8_t *>(rec.ptr), 1};
        a.st      = q4a_state{reinterpret_cast<uint8_t *>(slot.ptr), slot_n * 4, 0};
        a.ssm_off = conv_n * 4;
        a.Hk = Hk, a.Hv = Hv, a.S = S, a.dc = dc, a.eps = 1e-6f;
        a.qkv = qkvz.ptr, a.ld_qkv = ld, a.z = qkvz.ptr + cd, a.ld_z = ld;
        a.b = ba.ptr, a.ld_b = 2 * Hv, a.al = ba.ptr + Hv, a.ld_al = 2 * Hv;
        a.conv_w = conv_w.ptr, a.dt = dt.ptr, a.a = aa.ptr, a.norm_w = norm.ptr;
        a.x = x.ptr, a.beta = beta.ptr, a.g = gg.ptr, a.o = o.ptr, a.y = y.ptr, a.ld_y = vd;
        for (int T = 1; T <= T_max; ++T) {
            for (const bool window : {false, true}) {
                q4_step st{};
                st.T     = T;
                st.flags = window ? q4_step_window : 0;
                rec.put({st});
                a.seq.T_cap    = T;
                a.st.win       = window ? reinterpret_cast<uint8_t *>(win.ptr) : nullptr;
                a.st.win_bytes = window ? win_n * 4 : 0;
                a.win_log      = window ? 1 : 0;
                a.log_off      = conv_n * 4;
                std::vector<uint32_t> got[2][3];
                double                us[2];
                for (int rows = 0; rows < 2; ++rows) {
                    slot.put(slot0);
                    win.put(none);
                    Q4G_CHECK(cudaMemset(y.ptr, 0xff, (size_t) T_max * vd * 4));
                    for (int i = 0; i < 3; ++i) {  // each on the state the last one left
                        q4g_gdn_step_t1_v2(nullptr, a, 1, rows != 0);
                    }
                    got[rows][0] = slot.bits(slot_n), got[rows][1] = win.bits(win_n * T_max);
                    got[rows][2] = y.bits((size_t) T_max * vd);
                    constexpr int runs  = 200;
                    const auto    start = std::chrono::steady_clock::now();
                    for (int i = 0; i < runs; ++i) {
                        q4g_gdn_step_t1_v2(nullptr, a, 1, rows != 0);
                    }
                    Q4G_CHECK(cudaDeviceSynchronize());
                    const auto end = std::chrono::steady_clock::now();
                    us[rows]       = std::chrono::duration<double, std::micro>(end - start).count() / runs;
                }
                const char * const what[] = {"the slot", "the window", "the output"};
                for (int k = 0; k < 3; ++k) {
                    for (size_t i = 0; i < got[0][k].size(); ++i) {
                        if (got[1][k][i] != got[0][k][i]) {
                            std::fprintf(stderr, "T %d%s: %s, value %zu: a head at once %08x, by rows %08x\n", T,
                                         window ? ", window" : "", what[k], i, got[0][k][i], got[1][k][i]);
                            return 1;
                        }
                    }
                }
                std::printf("T %d%s: the same bits; a layer's step %.1f us, by rows %.1f us\n", T,
                            window ? ", window" : "", us[0], us[1]);
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
