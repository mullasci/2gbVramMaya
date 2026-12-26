// Project Maya - qwen4moe
//
// tests/qwen4moe/gpu/test_reserve.cpp - a start's device memory under the CPU emulation (#1559): the plan of one
// device, and what the backend does when the device does not have the room the plan counted on.
//
//   squeezed  the device refuses a device allocation (as it does when another program has taken memory since the
//             free figure was read - a browser on the card the display is on): the start does not die, the plan is
//             made again with more of the card left free, and the backend is made; nothing the refused attempt took
//             stays allocated
//   short     the same device refuses every attempt: the error names what was being placed and what to change
//             (--max-context, --kv q8, --reserve-gb)
//   tiers     resident does not fit (16 KiB of the device left): the routed experts that do not fit stay in RAM and
//             the backend starts - the resident plan is not a condition of a start
//   graphs    the device has room for few captured steps, or for none: steps of several sizes and drafts between them
//             come out as without captured steps, never more of them are held than there is room for, and the one-token
//             step stays captured. The end of a prompt is not captured at all
//
// The double forwards every call to the emulation's own q4_dev_ops (gpu/q4g_ctx.cu, q4g_backend.cu) and fails device
// allocations on demand; no other part of the path is stubbed, so the plan, the upload, the expert tiers, the state,
// the KV pages and the scratch are the backend's own.  Built by the generic rule of cmake/qwen4moe.cmake
// (q4_gpu_test_reserve_w<W>) and emulation only: a real card's free memory moves with other processes, which is what
// the double models.  Usage: run from the repository root.

#if !defined(Q4T_LINKED_LAUNCHERS)
#include "gpu/q4g_ctx.cu"
#include "gpu/q4g_attn.cu"
#include "gpu/q4g_attn_fast.cu"
#include "gpu/q4g_decode.cu"
#include "gpu/q4g_elem.cu"
#include "gpu/q4g_gdn.cu"
#include "gpu/q4g_gdn_fast.cu"
#include "gpu/q4g_gemm_tc.cu"
#include "gpu/q4g_pf_tc.cu"
#include "gpu/q4g_attn_pf.cu"
#include "gpu/q4g_gemm.cu"
#include "gpu/q4g_gemm_wide.cu"
#include "gpu/q4g_gemvf.cu"
#include "gpu/q4g_gemvp.cu"
#include "gpu/q4g_gemv.cu"
#include "gpu/q4g_gemvx.cu"
#include "gpu/q4g_dec_mm.cu"
#include "gpu/q4g_hc.cu"
#include "gpu/q4g_head.cu"
#include "gpu/q4g_hcfast.cu"
#include "gpu/q4g_moe.cu"
#include "gpu/q4g_moe_ram.cu"
#include "gpu/q4g_moe_share.cu"
#include "gpu/q4g_moefast.cu"
#include "gpu/q4g_norm.cu"
#include "gpu/q4g_ple.cu"
#include "gpu/q4g_qsa.cu"
#include "gpu/q4g_selftest.cu"
#include "gpu/q4g_pfil.cu"
#include "gpu/q4g_fitq.cu"
#include "gpu/q4g_backend.cu"
#else
#include "q4_dev_forward.h"
#include "gpu/q4g_ctx.h"
#include "gpu/q4k_fb.h"
#endif

#include "q4_model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fputc('\n', stderr);                                 \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

// The emulation's ops, with mib bytes or more of device memory refused `fail` times: the words are q4g_ctx's own
// ("q4g_ctx: out of memory: N bytes of device memory on device 0 (name): out of memory"), so the backend's retry sees
// exactly what a real driver's refusal gives it.  graph_room() does the same for captured steps.
class squeeze final : public q4_dev_ops, public q4_dev_fb {
  public:
    squeeze(std::unique_ptr<q4_dev_ops> real, int fail, uint64_t mib = 1)
        : real_(std::move(real)), fail_(fail), min_bytes_(mib << 20) {
        fb_ = dynamic_cast<q4_dev_fb *>(real_.get());
        if (fb_ == nullptr) {
            throw q4::error("the emulation's ops are not a q4_dev_fb");
        }
    }
    int refused() const { return refused_; }

    // From now on there is room for `most` captured steps of 4 MiB; tell: the free memory says so (it is a byte under
    // the backend's k_graph_room when they are all taken), else it stays the emulation's and the device refuses one
    // more.
    void graph_room(int most, bool tell) {
        most_    = most;
        tell_    = tell;
        refused_ = held_most_ = captured_ = 0;
    }
    int    held_most() const { return held_most_; }
    int    captured() const { return captured_; }
    size_t held() const { return held_.size(); }

    int         n_devices() const override { return real_->n_devices(); }
    q4_dev_info info(int dev) const override {
        q4_dev_info di = real_->info(dev);
        if (tell_) {
            di.mem_free = (24ull << 20) - 1 + ((uint64_t) (most_ - (int) held_.size()) << 22);
        }
        return di;
    }

    void * alloc(int dev, size_t bytes, q4_mem kind) override {
        if (kind == q4_mem::device && bytes >= min_bytes_ && fail_ > 0) {
            --fail_;
            ++refused_;
            throw q4::error("q4g_ctx: out of memory: " + std::to_string(bytes) + " bytes of device memory on device " +
                            std::to_string(dev) + " (" + real_->info(dev).name + "): out of memory");
        }
        return real_->alloc(dev, bytes, kind);
    }
    void release(int dev, void * p, q4_mem kind) override { real_->release(dev, p, kind); }

    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override { real_->copy(l, dst, src, n); }
    void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) override {
        real_->copy_peer(dst_dev, dst, src_dev, src, n);
    }
    void fill(const q4_launch & l, void * dst, int byte, size_t n) override { real_->fill(l, dst, byte, n); }

    int  event_record(const q4_launch & l) override { return real_->event_record(l); }
    void event_wait(const q4_launch & l, int ev) override { real_->event_wait(l, ev); }
    bool event_done(int ev) override { return real_->event_done(ev); }
    void event_free(int ev) override { real_->event_free(ev); }
    void sync(const q4_launch & l) override { real_->sync(l); }

    void graph_begin(const q4_launch & l) override { real_->graph_begin(l); }
    int  graph_end(const q4_launch & l) override {
        const int g = real_->graph_end(l);
        ++captured_;
        if (most_ >= 0 && (int) held_.size() >= most_) {
            real_->graph_free(g);
            ++refused_;
            throw q4::error("q4g_ctx: e: out of memory");
        }
        held_.insert(g);
        held_most_ = std::max(held_most_, (int) held_.size());
        return g;
    }
    void graph_launch(const q4_launch & l, int graph) override { real_->graph_launch(l, graph); }
    void graph_free(int graph) override {
        held_.erase(graph);
        real_->graph_free(graph);
    }

#define X(name, arg)                                       \
    void name(const q4_launch & l, const arg & a) override { real_->name(l, a); }
    Q4_DEV_FAMILIES(X)
#undef X

    // ---- the fallback kernels (q4_dev_fb): the backend runs them for a family a package has not landed
    void fb(const q4_launch & l, const q4a_fb & a) override { fb_->fb(l, a); }
    void set_fast(bool on) override { fb_->set_fast(on); }
    void set_prompt_fast(bool on) override { fb_->set_prompt_fast(on); }
    void set_verify_window(bool on) override { fb_->set_verify_window(on); }
    void set_fast_class(uint32_t cls) override { fb_->set_fast_class(cls); }
    void reserve_fast(int dev, uint64_t floats) override { fb_->reserve_fast(dev, floats); }

  private:
    std::unique_ptr<q4_dev_ops> real_;
    q4_dev_fb *                 fb_ = nullptr;
    int                         fail_      = 0;
    int                         refused_   = 0;
    uint64_t                    min_bytes_ = 0;
    int                         most_      = -1;  // captured steps there is room for (-1: any number)
    bool                        tell_      = false;
    std::set<int>               held_;
    int                         held_most_ = 0, captured_ = 0;
};

size_t emu_free() {
    size_t fr = 0, tot = 0;
    CHECK(hipMemGetInfo(&fr, &tot) == hipSuccess, "hipMemGetInfo");
    return fr;
}

q4::gpu_backend_options options(int64_t ctx, bool mtp) {
    q4::gpu_backend_options go;
    go.n_ctx        = ctx;
    go.n_seq_max    = 2;
    go.n_ubatch     = 64;
    go.kv_type      = "f32";
    go.repeatable   = true;
    go.mtp          = mtp;
    go.vram_reserve = 0;
    return go;
}

// squeezed: one refused allocation of 1 MiB or more is enough - the plan is made again and the backend comes out.
void test_squeezed(const std::string & name) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const size_t               fr0 = emu_free();
    {
        auto ops = std::unique_ptr<q4_dev_ops>(new squeeze(q4::make_gpu_dev_ops(options(512, m->has_mtp())), 1));
        squeeze * d = static_cast<squeeze *>(ops.get());
        std::unique_ptr<q4::backend> gpu;
        try {
            gpu = q4::make_dev_backend(*m, options(512, m->has_mtp()), std::move(ops));
        } catch (const std::exception & e) {
            CHECK(false, "squeezed: the start died where the plan can be made again: %s", e.what());
            return;
        }
        CHECK(d->refused() == 1, "squeezed: the refusal did not reach the backend (%d)", d->refused());
        CHECK(gpu->info().n_ctx == 512, "squeezed: n_ctx %lld", (long long) gpu->info().n_ctx);
        CHECK(gpu->memory().vram_used > 0, "squeezed: nothing in VRAM");
        CHECK(gpu->info().description.find("placement retried 1x") != std::string::npos,
              "squeezed: retry not noted in description: %s", gpu->info().description.c_str());
    }
    // (the whole device again once the backend is gone: the refused attempt's allocations were given back)
    CHECK(emu_free() == fr0, "squeezed: %zu bytes still allocated", fr0 - emu_free());
    std::printf("%s: squeezed (1 refusal) planned again and started\n", name.c_str());
}

// short: the device refuses every attempt - the message says what was being placed and what to change.
void test_short(const std::string & name) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    auto                       ops = std::unique_ptr<q4_dev_ops>(new squeeze(q4::make_gpu_dev_ops(options(512, false)),
                                                                              1 << 20));
    std::string                why;
    try {
        auto gpu = q4::make_dev_backend(*m, options(512, false), std::move(ops));
        CHECK(false, "short: a device with no room started");
        return;
    } catch (const std::exception & e) {
        why = e.what();
    }
    CHECK(why.find("out of memory") != std::string::npos, "short: %s", why.c_str());
    CHECK(why.find("while placing") != std::string::npos, "short: the placement is not named: %s", why.c_str());
    CHECK(why.find("--reserve-gb") != std::string::npos, "short: what to change is not named: %s", why.c_str());
    std::printf("%s: a device that stays short refuses the start: %.150s...\n", name.c_str(), why.c_str());
}

// tiers: room for everything but 16 KiB - the routed experts that do not fit are kept in RAM and the backend starts.
void test_tiers(const std::string & name) {
    std::unique_ptr<q4::model> m   = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const size_t               fr0 = emu_free();
    uint64_t                   used = 0;
    {
        auto gpu = q4::make_gpu_backend(*m, options(2048, m->has_mtp()));
        used     = gpu->memory().vram_used;
    }
    CHECK(emu_free() == fr0, "tiers: the first backend kept memory");
    q4::gpu_backend_options go = options(2048, m->has_mtp());
    go.vram_reserve            = fr0 - used + (16 << 10);   // (16 KiB of the device left for the whole start)
    try {
        auto gpu = q4::make_gpu_backend(*m, go);
        CHECK(gpu->info().experts_ram > 0, "tiers: 16 KiB short, no routed expert went to RAM (%s)",
              gpu->info().description.c_str());
        CHECK(gpu->info().experts_vram + gpu->info().experts_ram == gpu->info().experts_total,
              "tiers: %llu + %llu experts, the model has %llu", (unsigned long long) gpu->info().experts_vram,
              (unsigned long long) gpu->info().experts_ram, (unsigned long long) gpu->info().experts_total);
        std::printf("%s: resident does not fit - %llu experts on the device, %llu in RAM\n", name.c_str(),
                    (unsigned long long) gpu->info().experts_vram, (unsigned long long) gpu->info().experts_ram);
    } catch (const std::exception & e) {
        CHECK(false, "tiers: refused where the experts could go to RAM: %s", e.what());
    }
}

// The short end of a prompt, then steps of three sizes that want every row, as verifying drafts does, with single
// tokens after each; all that twice, with drafts after each size in the first round and at the end. Every row and draft
// of it.
struct short_steps {
    std::vector<std::vector<float>>   rows;
    std::vector<std::vector<int32_t>> drafts;
};

short_steps run_short_steps(q4::backend & b, bool drafts) {
    short_steps   r;
    const int32_t seq = b.seq_new();
    int32_t       at  = 0;
    const auto    put = [&](int64_t n, q4::logits_mode rows) {
        std::vector<int32_t> ids((size_t) n);
        for (int32_t & id : ids) {
            id = (int32_t) ((40 + 7 * (int64_t) at++) % b.info().n_vocab);
        }
        q4::seq_input in;
        in.n      = n;
        in.tokens = ids.data();
        q4::append_options opt;
        r.rows.emplace_back();
        opt.logits     = rows;
        opt.logits_out = &r.rows.back();
        (void) b.append(seq, in, opt);
    };
    const auto draft = [&]() {
        if (drafts) {
            r.drafts.emplace_back();
            (void) b.draft(seq, 50, 2, 0.0f, r.drafts.back());
        }
    };
    for (int round = 0; round < 2; ++round) {
        put(4, q4::logits_mode::last);
        for (int64_t n : {2, 5, 3}) {
            put(n, q4::logits_mode::all);
            put(1, q4::logits_mode::last);
            put(1, q4::logits_mode::last);
            if (round == 0) {
                draft();
            }
        }
    }
    draft();
    b.seq_free(seq);
    return r;
}

// graphs: room for few captured steps, or for none.
void test_graphs(const std::string & name) {
    std::unique_ptr<q4::model> m   = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const bool                 mtp = m->has_mtp();
    const auto same = [](const short_steps & a, const short_steps & b) {
        return a.rows == b.rows && a.drafts == b.drafts;
    };
    const auto on = [&](int most, bool tell, bool drafts, const auto & check) {
        auto      ops = std::unique_ptr<q4_dev_ops>(new squeeze(q4::make_gpu_dev_ops(options(512, mtp)), 0));
        squeeze * d   = static_cast<squeeze *>(ops.get());
        auto      gpu = q4::make_dev_backend(*m, options(512, mtp), std::move(ops));
        d->graph_room(most, tell);
        const short_steps got = run_short_steps(*gpu, drafts);
        check(*d, got);
    };
    for (const bool drafts : {false, true}) {
        if (drafts && !mtp) {
            continue;
        }
        const char * const what = drafts ? "with drafts" : "without drafts";
        short_steps        want;
        on(0, false, drafts, [&](const squeeze & d, const short_steps & got) {
            want = got;
            CHECK(d.captured() == 1 && d.held() == 0, "graphs: no room for any, %s: %d tried", what, d.captured());
        });
        int all = 0;
        on(-1, false, drafts, [&](const squeeze & d, const short_steps & got) {
            all = d.held_most();
            CHECK(same(got, want), "graphs: captured steps change the results (%s)", what);
            CHECK(all == (drafts ? 6 : 4) && d.captured() == all, "graphs: %d captured, %d held (%s)", d.captured(),
                  all, what);
        });
        // The one-token step, which runs in every turn, stays. The three sizes come in turn, so each is captured again
        // in the second round; there they take the place of the two of a draft, which are captured again at the end.
        const int most = drafts ? 4 : 2, times = drafts ? 11 : 7;
        for (const bool tell : {true, false}) {
            on(most, tell, drafts, [&](const squeeze & d, const short_steps & got) {
                const int made = d.captured() - d.refused();
                CHECK(same(got, want), "graphs: room for %d (%s): other results", most, what);
                CHECK(d.held_most() == most, "graphs: room for %d (%s): %d held", most, what, d.held_most());
                CHECK((d.refused() == 0) == tell, "graphs: room for %d (%s): %d refused", most, what, d.refused());
                CHECK(made == times, "graphs: room for %d (%s): %d captured", most, what, made);
            });
        }
        std::printf("%s: %d kinds of short step %s, and room for fewer of them\n", name.c_str(), all, what);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string name = argc > 1 ? argv[1] : "q4tiny-full";
#if defined(Q4_GPU_EMU)
    try {
        test_squeezed(name);
        test_short(name);
        test_tiers(name);
        test_graphs(name);
    } catch (const std::exception & e) {
        CHECK(false, "%s", e.what());
    }
#else
    std::printf("test_reserve: the CPU emulation only (a real card's free memory moves with other processes)\n");
#endif
    std::printf("test_reserve: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
