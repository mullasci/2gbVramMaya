// Project Maya - qwen4moe
//
// Tests for the memory side of the GPU backend (src/qwen4moe/q4_dev_tiers.h/.cpp and its hooks in q4_dev_weights.cpp,
// q4_dev_forward.cpp, q4_dev_backend.cpp), under the CPU emulation at warp widths 16, 32 and 64, on the tiny models
// of bench/qwen4moe (the Q8_0 KV store itself is tested with the G8 kernels: gpu/test_attn.cpp, gpu/test_qsa.cpp):
//   budget   q4_dev_usable: discrete = free - reserve; integrated = min(free - reserve, MemAvailable - max(8 GiB, 8 % of RAM));
//            the cap of MAYA_Q4_GPU_VRAM_MIB
//   profile  a profile written and read back gives the hot order (count descending, ties by index order)
//   kv place with VRAM short of the experts the KV pages go to RAM from a 64K context up, stay in VRAM below it
//            (the experts then go to RAM) and with MAYA_Q4_GPU_KV_RAM=0 (q4_mem_plan, host only); the indexer's raw
//            keys go with them only where that is asked for; the drive ring is kept from the pin budget only when
//            experts are left to the drive
//   head     rows of the output head on the CPU: the plan, the same bits for any share, and the start of a small card
//            as the card gets smaller: its prompt steps of 128 inputs, then of 64, then a refusal
//   routers  F32 values that fit 16 bits kept so on a small card: which, their bytes, and the usual start's rows
//   raw keys in RAM (the small card's start): cuts inside a pool, copies, states as bytes and restores leave the state
//            of a new sequence with the same tokens
//   set aside with the KV pages in RAM: a sequence comes back as it was, whatever ran in between, its restore points
//            too, also when other sequences took its pages; with the pages in VRAM the backend says that it cannot
//   ring     pinned memory short of the drive ring (a pin cap): the RAM tier's chunk goes back to the drive, the ring
//            is pinned, every selected expert's table entry and bytes are right; a cap below one slot is refused
//   tiers    (a) 50 % of the routed experts in VRAM, the others in pinned RAM read in place; (b) 30 % in VRAM by a
//            measured profile (the reference run's routing counts), RAM 50 % of the rest, the rest on the drive (read
//            into the ring when picked), the KV pages in RAM; (c) every routed expert on the drive: prompt rows
//            (logits all) and greedy decode rows equal the all-in-VRAM run's bit for bit (F32 KV on q4tiny-full: a,
//            b, c; Q8_0 KV on q4tiny-sparse, whose pools are kept in the KV type: b, c); the ring counts its lookups
//   q8       Q8_0 KV: the prompt in steps of 5 inputs = one step, a restore inside the prompt = the first run (bit
//            for bit); within a smoke bar N(5e-1) of the F32 KV run (the tiny models' random weights amplify the
//            rounding; 4.0 sets the real target against the oracle)
// Built by the generic rule of cmake/qwen4moe.cmake (q4_gpu_test_tiers_w<W>). Usage: run from the repository root;
// arguments: the models to run (F32 and Q8_0 KV, every setting); with Q4T_QUICK=1 Q8_0 KV and (b) only (sanitizers).

#if !defined(Q4T_LINKED_LAUNCHERS)
#include "gpu/q4g_ctx.cu"  // first: it defines the probe kernel of q4_gpu.h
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

#include "q4_dev_tiers.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4t_aside.h"
#include "q4t_window.h"
#include "q4t_tiny_fitq.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <utility>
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

const char * const k_env[] = {"MAYA_Q4_GPU_VRAM_MIB", "MAYA_Q4_GPU_EXPERTS_VRAM", "MAYA_Q4_GPU_EXPERTS_RAM",
                              "MAYA_Q4_GPU_KV_RAM", "MAYA_Q4_EXPERT_PROFILE", "MAYA_Q4_EXPERT_PROFILE_OUT",
                              "MAYA_Q4_GPU_EXPERT_TABLES", "MAYA_Q4_GPU_HEAD_HOST", "MAYA_Q4_GPU_RAM_BLOCKS",
                              "MAYA_Q4_GPU_DENSE_Q6"};

void env_clear() {
    for (const char * e : k_env) {
        unsetenv(e);
    }
}

std::vector<int32_t> tokens(int n, uint32_t vocab, uint32_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             s = seed * 2654435761ull + 12345;
    for (int i = 0; i < n; ++i) {
        s             = s * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) ((s >> 33) % vocab);
    }
    return t;
}

int argmax(const float * r, int64_t V) {
    int a = 0;
    for (int64_t i = 1; i < V; ++i) {
        a = r[i] > r[a] ? (int) i : a;
    }
    return a;
}

struct run_out {
    std::vector<float>   rows;  // prompt rows, then one row per decode step
    std::vector<int32_t> toks;  // the greedy tokens
};

std::vector<float> append(q4::backend & b, int32_t s, const std::vector<int32_t> & tok, q4::logits_mode mode,
                          int64_t chunk = 0, std::vector<int64_t> snaps = {}, q4::append_result * res = nullptr) {
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    std::vector<float> out;
    o.logits     = mode;
    o.logits_out = &out;
    o.chunk      = chunk;
    o.snap_at    = std::move(snaps);
    q4::append_result r = b.append(s, in, o);
    if (res) {
        *res = r;
    }
    return out;
}

run_out run(q4::backend & b, const std::vector<int32_t> & p, int n_dec, int64_t V) {
    run_out       o;
    const int32_t s = b.seq_new();
    o.rows          = append(b, s, p, q4::logits_mode::all);
    int32_t t       = argmax(o.rows.data() + o.rows.size() - (size_t) V, V);
    for (int k = 0; k < n_dec; ++k) {
        o.toks.push_back(t);
        const std::vector<float> r = append(b, s, {t}, q4::logits_mode::last);
        o.rows.insert(o.rows.end(), r.begin(), r.end());
        t = argmax(r.data(), V);
    }
    b.seq_free(s);
    return o;
}

std::unique_ptr<q4::backend> make(const q4::model & m, const char * kv) {
    q4::gpu_backend_options go;
    go.n_ctx      = 512;
    go.n_seq_max  = 2;
    go.n_ubatch   = 64;
    go.kv_type    = kv;
    go.repeatable = true;
    return q4::make_gpu_backend(m, go);
}

double rel(const std::vector<float> & y, const std::vector<float> & r) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < r.size() && i < y.size(); ++i) {
        d2 += ((double) y[i] - r[i]) * ((double) y[i] - r[i]);
        r2 += (double) r[i] * r[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

// ---- budget and profile (host only)
void test_budget() {
    q4_dev_info di;
    di.mem_free = 30ull << 30;
    q4::os::memory_info mi;
    mi.ram_total     = 100ull << 30;
    mi.ram_available = 50ull << 30;
    CHECK(q4_dev_usable(di, 512ull << 20, mi) == (30ull << 30) - (512ull << 20), "discrete budget");
    CHECK(q4_dev_usable(di, 512ull << 20, mi, 4ull << 30) == 4ull << 30, "discrete budget under a cap");
    di.integrated = true;
    // 8 % of 100 GiB = 8 GiB = the floor: min(30 - 0.5 reserve, 50 - 8) = 29.5; with 35 GiB available: 35 - 8 = 27
    CHECK(q4_dev_usable(di, 512ull << 20, mi) == (30ull << 30) - (512ull << 20), "integrated budget (GPU free less the reserve)");
    mi.ram_available = 35ull << 30;
    CHECK(q4_dev_usable(di, 512ull << 20, mi) == 27ull << 30, "integrated budget (MemAvailable)");
    mi.ram_total     = 200ull << 30;  // 8 % = 16 GiB above the floor
    mi.ram_available = 40ull << 30;
    CHECK(q4_dev_usable(di, 0, mi) == (40ull << 30) - (200ull << 30) / 100 * 8, "integrated budget (8 %%)");
    mi.ram_available = 4ull << 30;
    CHECK(q4_dev_usable(di, 0, mi) == 0, "integrated budget below the system's share");
    std::printf("budget: ok\n");

    const std::string path = "/tmp/q4tiers-profile-" + std::to_string((long) getpid()) + ".txt";
    std::vector<uint64_t> c(3 * 4, 0);
    c[1 * 4 + 2] = 9;  // layer 1 expert 2: hottest
    c[0 * 4 + 3] = 5;
    c[2 * 4 + 3] = 5;  // ties: by index order (expert-major): (0, 3) before (2, 3)
    q4_expert_profile_write(path, 3, 4, c);
    const std::vector<uint32_t> h = q4_expert_hot_order(path, 3, 4);
    CHECK(h.size() == 12 && h[0] == 1 * 4 + 2 && h[1] == 0 * 4 + 3 && h[2] == 2 * 4 + 3 && h[3] == 0 * 4 + 0 &&
              h[4] == 1 * 4 + 0,
          "hot order of a profile");
    bool threw = false;
    try {
        q4_expert_hot_order(path, 3, 5);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "a profile of another expert count is refused");
    // a start that plans more layers than the file holds (the MTP block, drafting turned on) or fewer reads the
    // layers it plans; the rows of the others are written back as they were
    const std::vector<uint32_t> h4 = q4_expert_hot_order(path, 4, 4);
    CHECK(h4.size() == 16 && h4[0] == 1 * 4 + 2 && h4[1] == 0 * 4 + 3 && h4[2] == 2 * 4 + 3, "a profile of fewer layers");
    const std::vector<uint32_t> h2 = q4_expert_hot_order(path, 2, 4);
    CHECK(h2.size() == 8 && h2[0] == 1 * 4 + 2 && h2[1] == 0 * 4 + 3 && h2[2] == 0 * 4 + 0, "a profile of more layers");
    std::vector<uint64_t> c2(2 * 4, 0);
    c2[1 * 4 + 2] = 7;
    q4_expert_profile_write(path, 2, 4, c2, {q4_profile_row{2, 3, 5}}, 3);
    const std::vector<uint32_t> h3 = q4_expert_hot_order(path, 3, 4);
    CHECK(h3.size() == 12 && h3[0] == 1 * 4 + 2 && h3[1] == 2 * 4 + 3, "the unplanned layer's rows are kept");
    std::remove(path.c_str());
    std::printf("profile: ok\n");
}

// ---- where the KV pages go (q4_mem_plan, host only): in VRAM below a 64K context; from 64K up they go to RAM only
// when they must (the weights that have to be on the device do not fit beside them) or when the plan says the experts
// they would bring back cost more bus traffic a token than the pages (q4_kv_to_ram: many sequences, a large
// shortfall). A small shortfall with one sequence sends a few experts to RAM instead. MAYA_Q4_GPU_KV_RAM=0|1 decides
// by hand.
void test_kv_place() {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/q4tiny-full.gguf");
    q4w_options                wo;
    wo.embd = 0;
    uint64_t w = 0;
    for (uint64_t x : q4w_make_plan(*m, wo).dev_bytes) {
        w += x;
    }
    // the rule by itself: bytes of pages, bytes that do not fit, must, sequences, experts picked of how many, the
    // chunk, whether a chunk reads a RAM-held expert once
    CHECK(!q4_kv_to_ram(0, 100, true, 1, 8, 256, 1, false), "no pages: nothing to move");
    CHECK(q4_kv_to_ram(1000, 0, true, 1, 8, 256, 1, false), "the pages must go");
    CHECK(!q4_kv_to_ram(1000, 0, false, 1, 8, 256, 1, false), "everything fits");
    // experts read once a pick (the per-slot path), tokens one by one
    CHECK(!q4_kv_to_ram(1000, 10, false, 1, 8, 256, 1, false), "a few experts short, one sequence: the experts go");
    CHECK(!q4_kv_to_ram(1000, 1000, false, 16, 8, 256, 1, false), "16 sequences: 1000 * 8 / 256 = 31 against 62");
    CHECK(q4_kv_to_ram(1000, 1000, false, 64, 8, 256, 1, false), "64 sequences: 31 against 15: the pages go");
    // ... in prompt chunks: the pages are read once a chunk, the experts still once a pick: the pages go
    CHECK(!q4_kv_to_ram(1000, 10, false, 1, 8, 256, 2048, false), "per pick, chunk 2048, ten bytes short: 0.3 against 0.5");
    CHECK(q4_kv_to_ram(1000, 100, false, 1, 8, 256, 2048, false), "... a hundred short: 3.1 against 0.5: the pages go");
    CHECK(q4_kv_to_ram(11220, 4976, false, 16, 8, 256, 2048, false), "two 24 GB cards, GGUF: the pages go");
    // experts read once a chunk too (the batched path through tables): the bytes that return against one sequence
    CHECK(!q4_kv_to_ram(11220, 610, false, 16, 8, 256, 2048, true), "two 24 GB cards, FITQ: 610 against 701, they stay");
    CHECK(q4_kv_to_ram(11220, 2000, false, 16, 8, 256, 2048, true), "... a larger shortfall: 2000 against 701");
    CHECK(!q4_kv_to_ram(1000, 900, false, 1, 8, 256, 2048, true), "one sequence: never more than its own pages");
    q4_dev_info di;  // discrete
    q4_mem_need need;
    need.fixed  = 1 << 20;
    need.kv     = w / 4;
    di.mem_free = need.fixed + w + need.kv / 4;  // room for the weights, not for the KV pages too
    q4_mem_knobs k;
    for (int64_t ctx : {65536, 32768}) {  // one sequence, a small shortfall: the pages stay, experts go to RAM
        need.n_ctx = ctx;
        q4w_plan           p;
        const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, need, k, p);
        CHECK(!s.kv_ram, "n_ctx %lld, one sequence: KV pages in %s", (long long) ctx, s.kv_ram ? "RAM" : "VRAM");
        CHECK(p.ram_bytes + p.file_bytes > 0, "n_ctx %lld: no expert outside VRAM", (long long) ctx);
    }
    {  // the same shortfall with many sequences (a token reads one of them): the pages go, from 64K only
        q4_mem_need many = need;
        many.n_seq       = 4096;
        for (int64_t ctx : {65536, 32768}) {
            many.n_ctx = ctx;
            q4w_plan           p;
            const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, many, k, p);
            CHECK(s.kv_ram == (ctx >= 65536), "n_ctx %lld, 4096 sequences: KV pages in %s", (long long) ctx,
                  s.kv_ram ? "RAM" : "VRAM");
            CHECK((p.ram_bytes + p.file_bytes > 0) == (ctx < 65536), "n_ctx %lld, 4096 sequences: experts outside "
                  "VRAM: %llu bytes", (long long) ctx, (unsigned long long) (p.ram_bytes + p.file_bytes));
        }
    }
    {  // pages larger than the device: they must go
        q4_mem_need big = need;
        big.kv          = 4 * w;
        big.n_ctx       = 65536;
        q4w_plan p;
        CHECK(q4_mem_plan(*m, wo, di, 0, 0, big, k, p).kv_ram, "pages that cannot fit go to RAM");
        CHECK(p.ram_bytes + p.file_bytes == 0, "... and every expert stays in VRAM");
    }
    k.kv_ram   = 0;
    need.n_ctx = 65536;
    q4w_plan p;
    CHECK(!q4_mem_plan(*m, wo, di, 0, 0, need, k, p).kv_ram, "MAYA_Q4_GPU_KV_RAM=0 at 64K");
    k.kv_ram = 1;
    q4w_plan p1;
    CHECK(q4_mem_plan(*m, wo, di, 0, 0, need, k, p1).kv_ram, "MAYA_Q4_GPU_KV_RAM=1 at 64K");
    k.kv_ram = 0;

    // the indexer's raw keys: part of what is fixed on the device, but for the start of a small card, where they go
    // with the pages. The weights then get their room
    need.kraw  = 1 << 16;
    need.fixed = (1 << 20) + need.kraw;
    for (const bool follows : {false, true}) {
        for (const int ram : {0, 1}) {
            for (const uint64_t raw : {need.kraw, (uint64_t) 0}) {
                q4_mem_need n  = need;
                n.kraw         = raw;
                k.kraw_follows = follows;
                k.kv_ram       = ram;
                q4_dev_info short_of = di;  // (not all experts fit, or the plan names no budget)
                short_of.mem_free    = n.fixed + (ram == 1 ? 0 : n.kv) + w - (1 << 18);
                q4w_plan           p2;
                const q4_mem_split s    = q4_mem_plan(*m, wo, short_of, 0, 0, n, k, p2);
                const bool         want = follows && ram == 1 && raw > 0;
                const uint64_t     left = w - (1 << 18) + (want ? raw : 0);
                CHECK(s.kraw_ram == want && s.kv_ram == (ram == 1),
                      "raw keys: follow %d, KV pages in RAM %d, %llu bytes: in RAM %d", (int) follows, ram,
                      (unsigned long long) raw, (int) s.kraw_ram);
                CHECK(s.budget == left, "raw keys: %llu bytes for the weights, not %llu",
                      (unsigned long long) s.budget, (unsigned long long) left);
                bool said = false;
                for (const std::string & note : s.notes) {
                    said = said || note.find("QSA raw keys in RAM") != std::string::npos;
                }
                CHECK(said == want, "raw keys: the start line %s", said ? "names them" : "does not name them");
            }
        }
    }
    k          = q4_mem_knobs();
    k.kv_ram   = 0;
    need.fixed = 1 << 20;
    need.kraw  = 0;
    std::printf("kv place: ok\n");

    // the drive tier's ring is kept from the pin budget before the RAM tier, only when experts are left to the drive
    k                  = q4_mem_knobs();
    k.experts_vram_pct = 0;
    need.kv            = 0;
    need.n_ctx         = 512;
    need.t_cap         = 4;
    for (int pct : {50, 100}) {
        k.experts_ram_pct = pct;
        q4w_plan           p2;
        const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, need, k, p2);
        CHECK((s.ring > 0) == (pct < 100) && (p2.file_bytes > 0) == (pct < 100),
              "RAM %d %%: ring %llu, %llu bytes on the drive", pct, (unsigned long long) s.ring,
              (unsigned long long) p2.file_bytes);
    }
    std::printf("ring kept: ok\n");
}

// ---- rows of the output head on the CPU (MAYA_Q4_GPU_HEAD_HOST, q4w_options::head_host_rows).
// The plan: nothing changes while the weights besides the experts fit; short of that, as many rows as it takes go to
// the CPU, in whole blocks of 128 for the card; past the head, and with 0, the start is refused as before.
void test_head_host_plan() {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/q4tiny-full.gguf");
    q4w_options                wo;
    wo.embd = 0;
    q4_dev_info di;
    di.backend = "emu";
    q4_mem_need need;
    need.fixed    = 1 << 20;
    need.head_row = 128;
    q4_mem_knobs k;
    const q4w_plan full = q4w_make_plan(*m, wo);
    const int32_t  V    = full.host.output.n_out;
    const uint64_t rb   = full.host.output.row_bytes;
    // what the start needs with every expert in RAM: the smallest device it is planned for without the CPU's help
    k.head_host = 0;
    uint64_t lo = 0, hi = 1ull << 30;
    while (hi - lo > 1) {
        const uint64_t mid = (lo + hi) / 2;
        di.mem_free        = mid;
        q4w_plan p;
        try {
            q4_mem_plan(*m, wo, di, 0, 0, need, k, p);
            hi = mid;
        } catch (const q4_no_room &) {
            lo = mid;
        }
    }
    k.head_host = -1;
    {
        di.mem_free = hi;
        q4w_plan p;
        q4_mem_plan(*m, wo, di, 0, 0, need, k, p);
        CHECK(p.head_dev_rows == 0, "the start fits: %d rows on the card", p.head_dev_rows);
    }
    int32_t last = V;
    for (uint64_t miss : {uint64_t{1}, 130 * (rb + 128), 260 * (rb + 128)}) {
        di.mem_free = hi - miss;
        q4w_plan p;
        try {
            const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, need, k, p);
            CHECK(p.head_dev_rows > 0 && p.head_dev_rows % 128 == 0 && p.head_dev_rows <= last,
                  "%llu bytes short: %d rows on the card", (unsigned long long) miss, p.head_dev_rows);
            CHECK((uint64_t) (V - p.head_dev_rows) * (rb + 128) >= miss, "%llu bytes short: too few rows moved",
                  (unsigned long long) miss);
            CHECK((uint64_t) (V - p.head_dev_rows) * (rb + 128) <= miss + 256 + 129 * (rb + 128),
                  "%llu bytes short: more rows moved than needed", (unsigned long long) miss);
            bool said = false;
            for (const std::string & n : s.notes) {
                said = said || n.find("on the CPU") != std::string::npos;
            }
            CHECK(said, "the plan does not say that rows are on the CPU");
            last = p.head_dev_rows;
        } catch (const std::exception & e) {
            CHECK(false, "%llu bytes short: %s", (unsigned long long) miss, e.what());
        }
    }
    const auto refused = [&](const q4w_options & o, const q4_dev_info & d) {
        q4w_plan p;
        try {
            q4_mem_plan(*m, o, d, 0, 0, need, k, p);
        } catch (const q4_no_room &) {
            return true;
        }
        return false;
    };
    di.mem_free = hi - (uint64_t) V * (rb + 128);
    CHECK(refused(wo, di), "short by the whole head: not refused");
    di.mem_free = hi - 1;
    q4_dev_info hip = di;
    hip.backend     = "hip";
    CHECK(refused(wo, hip), "a backend without the step: not refused");
    k.head_host = 0;
    CHECK(refused(wo, di), "MAYA_Q4_GPU_HEAD_HOST=0: not refused");
    std::printf("head rows on the CPU, the plan: ok\n");
}

// The step: the same bits whatever the share of the CPU, with --repeatable the bits of the whole head on the card; and
// the start on a card that gets smaller: the usual one, then the small card's (short steps, KV pages in RAM), then a
// refusal, with the same rows as long as there is one.
void test_head_host_run(const std::string & name) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const int64_t              V = m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 5);
    q4::gpu_backend_options    go;
    go.n_ctx     = 512;
    go.n_seq_max = 2;
    go.n_ubatch  = 64;
    go.kv_type   = "f32";
    for (const bool repeatable : {true, false}) {
        go.repeatable = repeatable;
        run_out ref;
        for (const char * pct : {"", "1", "50", "100"}) {
            env_clear();
            if (*pct) {
                setenv("MAYA_Q4_GPU_HEAD_HOST", pct, 1);
            } else if (!repeatable) {
                continue;  // (the fast head of the card rounds in another order)
            }
            auto          b = q4::make_gpu_backend(*m, go);
            const run_out o = run(*b, p, 3, V);
            CHECK(!*pct || b->info().description.find("on the CPU") != std::string::npos, "%s: no head rows on the CPU",
                  name.c_str());
            if (ref.rows.empty()) {
                ref = o;
            }
            CHECK(o.rows == ref.rows && o.toks == ref.toks, "%s, repeatable %d, head host '%s': rows differ (rel %.3e)",
                  name.c_str(), (int) repeatable, pct, rel(o.rows, ref.rows));
        }
    }
    env_clear();
    setenv("Q4_EMU_DISCRETE", "1", 1);
    go.repeatable         = true;
    go.n_ubatch           = 512;
    const run_out ref     = run(*q4::make_gpu_backend(*m, go), p, 3, V);
    int           n_small = 0, n_usual = 0;
    bool          refused = false;
    uint64_t      free0   = q4::make_gpu_dev_ops(go)->info(0).mem_free;
    go.vram_reserve_given = true;
    for (uint64_t cap = 256; cap > 0 && !refused; cap -= 8) {
        go.vram_reserve = free0 > (cap << 20) ? free0 - (cap << 20) : 0;
        try {
            auto       b     = q4::make_gpu_backend(*m, go);
            const bool small = b->info().description.find("small card") != std::string::npos;
            CHECK(b->info().drafts_cost_time == small, "%s: small card %d, a draft's time", name.c_str(), (int) small);
            CHECK(small || n_small == 0, "%llu MiB: the usual start on a smaller card than a small one",
                  (unsigned long long) cap);
            if (small && n_small == 0) {
                const run_out o = run(*b, p, 3, V);
                CHECK(o.rows == ref.rows && o.toks == ref.toks, "%s, small card: rows differ (rel %.3e)", name.c_str(),
                      rel(o.rows, ref.rows));
                CHECK(b->info().description.find("KV pages in RAM") != std::string::npos, "small card: KV pages not in RAM");
                std::printf("  %s at %llu MiB: %s\n", name.c_str(), (unsigned long long) cap,
                            b->info().description.c_str());
            }
            (small ? n_small : n_usual) += 1;
        } catch (const std::exception & e) {
            CHECK(std::string(e.what()).find("the device has") != std::string::npos, "%llu MiB: %s",
                  (unsigned long long) cap, e.what());
            refused = true;
        }
    }
    CHECK(n_usual > 0 && n_small > 0 && refused, "%s: %d usual starts, %d small ones, refused %d", name.c_str(), n_usual,
          n_small, (int) refused);
    // prompt steps of 128 inputs, and in the last room there is before a refusal steps of 64; what is asked for stands
    const auto steps = [&](uint64_t room) {  // of the small card's start; 0: refused
        go.vram_reserve = free0 - room;
        try {
            const std::string said = q4::make_gpu_backend(*m, go)->info().description;
            const size_t      at   = said.find("prompt steps of ");
            return at == std::string::npos ? -1 : std::atoi(said.c_str() + at + 16);
        } catch (const q4::error &) {
            return 0;
        }
    };
    uint64_t least = 0, most = 256ull << 20;  // refused, and not
    while (most - least > 1024) {
        const uint64_t mid = (least + most) / 2;
        (steps(mid) == 0 ? least : most) = mid;
    }
    CHECK(steps(most) == 64, "%s: steps of %d in the least room", name.c_str(), steps(most));
    CHECK(run(*q4::make_gpu_backend(*m, go), p, 3, V).rows == ref.rows, "%s, least room: rows differ", name.c_str());
    uint64_t room = most;
    while (steps(room) == 64 && room < (256ull << 20)) {
        room += 64 << 10;
    }
    CHECK(steps(room) == 128 && room < most + (8 << 20), "%s: steps of %d with %llu KiB more", name.c_str(),
          steps(room), (unsigned long long) ((room - most) >> 10));
    int asked = 0;
    for (const int32_t n : {32, 300}) {  // (steps() is negative where the usual start has room for such steps)
        go.n_ubatch = n;
        for (uint64_t in = most + (8ull << 20); in > most; in -= 512 << 10) {
            const int is = steps(in);
            CHECK(is <= 0 || is == n, "%s: steps of %d where %d were asked for", name.c_str(), is, n);
            asked += is == n;
        }
    }
    CHECK(asked > 0, "%s: no small card's start with steps that were asked for", name.c_str());
    unsetenv("Q4_EMU_DISCRETE");
    std::printf("head rows on the CPU, %s: ok\n", name.c_str());
}

// The small card's start keeps the indexer's raw keys in RAM. Tokens that follow each other never read them. What does
// is a cut inside a pool (of a verify window; back to a restore point that came as bytes), a copy of the sequence and
// its state as bytes, which hold the raw keys themselves. After each of them the state has to be that of a new sequence
// that got the same tokens at once, and both starts have to give the same rows and states.
void test_small_cuts(const std::string & name) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const int64_t              V = m->hp().n_vocab, kp = m->hp().kpool;
    q4::gpu_backend_options    go;
    go.n_ctx              = 512;
    go.n_seq_max          = 3;
    go.kv_type            = "f16";
    go.repeatable         = true;
    go.vram_reserve_given = true;
    go.verify_window      = 8;
    env_clear();
    setenv("Q4_EMU_DISCRETE", "1", 1);
    const uint64_t free0 = q4::make_gpu_dev_ops(go)->info(0).mem_free;
    struct got {
        std::vector<float>                rows;
        std::vector<std::vector<uint8_t>> states;
    } out[2];
    bool have[2] = {false, false};  // the usual start, the small card's
    for (uint64_t cap = 256; cap > 0 && !have[1]; cap -= 8) {
        go.vram_reserve = free0 > (cap << 20) ? free0 - (cap << 20) : 0;
        auto       b    = q4::make_gpu_backend(*m, go);
        const auto said = b->info().description;
        const int  i    = said.find("small card") != std::string::npos ? 1 : 0;
        if (have[i]) {
            continue;
        }
        have[i] = true;
        CHECK((said.find("QSA raw keys in RAM") != std::string::npos) == (i == 1), "%s: %s", name.c_str(),
              said.c_str());
        got &                o = out[i];
        const int32_t        s = b->seq_new(), s2 = b->seq_new(), fresh = b->seq_new();
        std::vector<int32_t> held, held2;  // what s and s2 have to hold
        const auto           add = [&](int32_t to, int64_t n, uint32_t seed) {
            const std::vector<int32_t> t = tokens((int) n, (uint32_t) V, seed);
            const std::vector<float>   r = append(*b, to, t, q4::logits_mode::last);
            o.rows.insert(o.rows.end(), r.begin(), r.end());
            (to == s ? held : held2).insert((to == s ? held : held2).end(), t.begin(), t.end());
        };
        const auto state = [&](int32_t of, const char * after) {
            std::vector<uint8_t> x, y;
            b->seq_write(of, x);
            b->seq_clear(fresh);
            append(*b, fresh, of == s ? held : held2, q4::logits_mode::last);
            b->seq_write(fresh, y);
            CHECK(x == y, "%s, %s start: after %s the state is not a new sequence's", name.c_str(),
                  i == 1 ? "small" : "usual", after);
            o.states.push_back(std::move(x));
        };
        add(s, kp + 1, 1);
        for (const int64_t keep : {kp, kp / 2 + 1}) {  // windows of 8 tokens, cut back to lengths inside a pool
            const std::vector<int32_t> w  = tokens(8, (uint32_t) V, 10 + (uint32_t) keep);
            const int64_t              n0 = b->seq_len(s);
            q4::seq_input              in;
            q4::append_options         ao;
            std::vector<float>         r;
            in.n = 8, in.tokens = w.data();
            ao.logits = q4::logits_mode::all, ao.logits_out = &r, ao.verify_window = true;
            b->append(s, in, ao);
            o.rows.insert(o.rows.end(), r.begin(), r.end());
            b->window_keep(s, n0 + keep);
            held.insert(held.end(), w.begin(), w.begin() + keep);
            CHECK((n0 + keep) % kp != 0, "%s: a cut between two pools reads no raw keys", name.c_str());
            add(s, 1, 20 + (uint32_t) keep);
        }
        state(s, "two cut windows");
        b->seq_copy(s, s2);
        held2 = held;
        const q4::restore_point rp = b->rp_take(s);  // its bytes have no pool: a restore takes it from the raw keys
        std::vector<uint8_t>    rb;
        CHECK(rp.pos % kp != 0, "%s: a restore point between two pools reads no raw keys", name.c_str());
        b->rp_write(rp.id, rb);
        const q4::restore_point rq = b->rp_read(rb.data(), rb.size());
        add(s2, kp, 30);
        state(s2, "a copy");
        add(s, kp + 1, 31);
        b->seq_restore(s, rq.id);
        held.resize((size_t) rq.pos);
        add(s, 2, 32);
        state(s, "a restore");
        b->seq_clear(s2);  // (and other tokens' raw keys where the state's go)
        append(*b, s2, tokens((int) held.size(), (uint32_t) V, 33), q4::logits_mode::last);
        b->seq_read(s2, o.states.back().data(), o.states.back().size());
        b->seq_restore(s2, rq.id);
        held2.assign(held.begin(), held.begin() + (std::ptrdiff_t) rq.pos);
        add(s2, 1, 34);
        state(s2, "a state read and restored");
    }
    CHECK(have[0] && have[1], "%s: the usual start %d, the small one %d", name.c_str(), (int) have[0], (int) have[1]);
    CHECK(out[0].rows == out[1].rows, "%s: rows after cuts differ (rel %.3e)", name.c_str(),
          rel(out[1].rows, out[0].rows));
    CHECK(out[0].states == out[1].states, "%s: the states as bytes differ", name.c_str());
    unsetenv("Q4_EMU_DISCRETE");
    std::printf("raw keys in RAM, %s: ok\n", name.c_str());
}

// A sequence set aside in the backend, where its KV pages lie in RAM (q4t_aside.h)
void test_set_aside(const std::string & name) {
    env_clear();
    q4t::aside_report rep;
    q4t::aside_cases("bench/qwen4moe/" + name + ".gguf", {256, {6}, 7, 5, 6}, rep);
    CHECK(rep.fails == 0, "%s set aside: %d of %d checks", name.c_str(), rep.fails, rep.checks);
    std::printf("set aside in the backend, %s: ok\n", name.c_str());
}

// Drafting on a card without room (q4t_window.h): `--window [models]`, a run of its own as it takes a while,
// `--ahead [models]`, drafts begun before their token is known, and `--picks [models]`, what is picked from the rows.
int window_main(int argc, char ** argv) {
    const std::string        what(argv[1]);
    q4t::aside_report        rep;
    std::vector<std::string> names(argv + 2, argv + argc);
    if (names.empty()) {
        names = {"q4tiny-sparse", "q4tiny-full"};
    }
    for (const std::string & name : names) {
        try {
            if (what == "--ahead") {
                q4t::ahead_cases("bench/qwen4moe/" + name + ".gguf", rep);
            } else if (what == "--picks") {
                q4t::picks_cases("bench/qwen4moe/" + name + ".gguf", rep);
            } else {
                q4t::window_cases("bench/qwen4moe/" + name + ".gguf", rep, std::getenv("Q4T_QUICK") != nullptr);
            }
        } catch (const std::exception & e) {
            rep.check(false, name + " threw: " + e.what());
        }
        std::printf("%s: %d checks so far, %d failed\n", name.c_str(), rep.checks, rep.fails);
    }
    std::printf("test_tiers %s: %s\n", argv[1], rep.fails ? "FAILED" : "ok");
    return rep.fails ? 1 : 0;
}

// ---- Q8_0 matrices as Q6_K (MAYA_Q4_GPU_DENSE_Q6, q4w_options::dense_q6): which ones, what the card then holds, and a
// backend with the setting: other rows than without it, but near them; the same with 0 and under --repeatable.
void test_dense_q6(const std::string & name) {
    std::unique_ptr<q4::model>  m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    q4::gpu_backend_options     go;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    q4w_options                 wo;
    wo.embd          = 0;
    const q4w_plan p0 = q4w_make_plan(*m, wo);
    wo.dense_q6       = true;
    q4w_plan p        = q4w_make_plan(*m, wo);
    q4w_upload(*ops, p);
    uint64_t saved = 0;
    int      n_q6 = 0, bad = 0;
    for (const q4w_tensor & t : p.tensors) {
        if (t.kind != q4w_kind::raw || t.experts || t.dptr == nullptr) {
            continue;
        }
        const std::string & n    = t.t->name;
        const bool          pick = t.t->type == q4::T_Q8_0 && t.t->ne[0] % 256 == 0 &&
                          (n.find(".attn_q.") != std::string::npos || n.find(".attn_k.") != std::string::npos ||
                           n.find(".attn_v.") != std::string::npos || n.find(".attn_output.") != std::string::npos ||
                           n.find(".ssm_out.") != std::string::npos || n.find("hc_attn_up.") != std::string::npos ||
                           n.find("hc_ffn_up.") != std::string::npos);
        CHECK(t.dense_q6 == pick, "%s, %s: as Q6_K %d", name.c_str(), n.c_str(), (int) t.dense_q6);
        const int64_t        k = t.t->ne[0], rows = t.t->nrows();
        const uint64_t       rb = q4::row_bytes(t.dense_q6 ? (uint32_t) q4::T_Q6_K : t.t->type, k);
        std::vector<float>   f((size_t) k);
        std::vector<uint8_t> want((size_t) rb);
        for (int64_t r = 0; r < rows && t.bytes == (uint64_t) rows * rb; ++r) {
            const uint8_t * src = t.t->data + (uint64_t) r * q4::row_bytes(t.t->type, k);
            if (t.dense_q6) {
                q4::dequantize_row(t.t->type, src, f.data(), k);
                q4::quantize_row_q6_K_fit(f.data(), want.data(), k);
            } else {
                std::memcpy(want.data(), src, (size_t) rb);
            }
            bad += std::memcmp(want.data(), t.dptr + (uint64_t) r * rb, (size_t) rb) != 0;
        }
        CHECK(t.bytes == (uint64_t) rows * rb, "%s: %llu bytes", n.c_str(), (unsigned long long) t.bytes);
        n_q6 += t.dense_q6;
        saved += t.dense_q6 ? (uint64_t) t.t->nelements() / 256 * 62 : 0;
    }
    CHECK(n_q6 > 0 && bad == 0, "%s: %d matrices as Q6_K, %d rows on the card are not as expected", name.c_str(),
          n_q6, bad);
    CHECK(p0.dev_bytes[0] >= p.dev_bytes[0] + saved - 256 * (uint64_t) n_q6, "%s: the plan saves %llu bytes of %llu",
          name.c_str(), (unsigned long long) (p0.dev_bytes[0] - p.dev_bytes[0]), (unsigned long long) saved);
    const q4w_layer & L = p.dev.layers[0];
    CHECK(L.hc_attn_up.type == q4::T_Q6_K && L.hc_attn_up.row_bytes == q4::row_bytes(q4::T_Q6_K, L.hc_attn_up.n_in),
          "%s: the card's view of a mixer is type %u", name.c_str(), L.hc_attn_up.type);
    q4w_release(*ops, p);

    const int64_t              V = m->hp().n_vocab;
    const std::vector<int32_t> t = tokens(12, (uint32_t) V, 5);
    go.n_ctx     = 512;
    go.n_seq_max = 2;
    go.n_ubatch  = 64;
    go.kv_type   = "f32";
    for (const bool repeatable : {false, true}) {
        go.repeatable = repeatable;
        env_clear();
        const run_out ref = run(*q4::make_gpu_backend(*m, go), t, 3, V);
        setenv("MAYA_Q4_GPU_DENSE_Q6", "0", 1);
        CHECK(run(*q4::make_gpu_backend(*m, go), t, 3, V).rows == ref.rows, "%s: 0 is not off", name.c_str());
        setenv("MAYA_Q4_GPU_DENSE_Q6", "1", 1);
        const run_out o = run(*q4::make_gpu_backend(*m, go), t, 3, V);
        const double  d = rel(std::vector<float>(o.rows.begin(), o.rows.begin() + 12 * V),
                              std::vector<float>(ref.rows.begin(), ref.rows.begin() + 12 * V));
        CHECK(repeatable ? o.rows == ref.rows : d > 0.0 && d < 0.1, "%s, repeatable %d: the rows differ by %.3e",
              name.c_str(), (int) repeatable, d);
        std::printf("  %s, repeatable %d: %d matrices as Q6_K, rows differ by %.3e\n", name.c_str(), (int) repeatable,
                    repeatable ? 0 : n_q6, d);
    }
    env_clear();
}

// The routers of a 16-bit model, F32 in its file, kept as BF16 on a small card (q4w_options::f32_as_bf16): which ones,
// their bytes and the card's view of them; and the small card's start gives the rows of the usual one. The tiny models'
// values are 32-bit ones, which stay as they are, so the test writes copies of a model: one with the low halves of
// these values cleared, as the real model's files have them, and one where a value of layer 1 has a low bit.
void test_f32_as_bf16(const std::string & name) {
    namespace fs = std::filesystem;
    const std::string            path = "bench/qwen4moe/" + name + ".gguf";
    std::unique_ptr<q4::model>   m    = q4::model::load(path);
    std::ifstream                in(path, std::ios::binary);
    std::vector<uint8_t>         file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::vector<int32_t>   p = tokens(12, (uint32_t) m->hp().n_vocab, 5);
    const fs::path               dir = fs::path("/tmp") / ("q4tiers-f32-" + std::to_string((long) getpid()));
    fs::create_directories(dir);
    const auto place = [&](const q4::gguf_tensor * t) {  // of a tensor's bytes in the file
        const auto at = std::search(file.begin(), file.end(), t->data, t->data + t->nbytes);
        CHECK(at != file.end(), "%s: not found in the file", t->name.c_str());
        return (size_t) (at - file.begin());
    };
    size_t low = 0;  // a byte of layer 1's shared gate that the second copy sets
    std::vector<std::pair<size_t, size_t>> spans;
    for (size_t il = 0; il < m->w().layers.size(); ++il) {
        for (const q4::gguf_tensor * t : {m->w().layers[il].ffn_gate_inp, m->w().layers[il].ffn_gate_inp_shexp}) {
            spans.push_back({place(t), (size_t) t->nbytes});
            low = il == 1 ? spans.back().first + 8 : low;
        }
    }
    for (const auto & s : spans) {
        for (size_t i = 0; i < s.second; i += 4) {
            file[s.first + i] = file[s.first + i + 1] = 0;
        }
    }
    const auto load = [&](const char * as) {
        const std::string to = (dir / as).string();
        std::ofstream(to, std::ios::binary)
            .write(reinterpret_cast<const char *>(file.data()), (std::streamsize) file.size());
        return q4::model::load(to);
    };
    const std::unique_ptr<q4::model> half = load("half.gguf");
    file[low]                             = 1;
    const std::unique_ptr<q4::model> most = load("most.gguf");

    q4::gpu_backend_options     go;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    for (const q4::model * x : {m.get(), half.get(), most.get()}) {
        q4w_options wo;
        wo.embd           = 0;
        wo.mtp            = m->has_mtp();
        const q4w_plan p0 = q4w_make_plan(*x, wo);
        wo.f32_as_bf16    = true;
        q4w_plan       pl = q4w_make_plan(*x, wo);
        q4w_upload(*ops, pl);
        uint64_t saved = 0;
        int      n = 0, bad = 0;
        for (const q4w_tensor & t : pl.tensors) {
            const bool router = t.t->name.find(".ffn_gate_inp") != std::string::npos;
            const bool pick   = router && x != m.get() && (x == half.get() || t.layer != 1);
            CHECK(t.f32_bf16 == pick, "%s: in 16 bits %d", t.t->name.c_str(), (int) t.f32_bf16);
            if (router && t.dptr != nullptr) {
                const size_t step = t.f32_bf16 ? 2 : 4;
                CHECK(t.bytes == t.t->nbytes / 4 * step, "%s: %llu bytes", t.t->name.c_str(),
                      (unsigned long long) t.bytes);
                for (uint64_t i = 0; i < t.t->nbytes / 4; ++i) {
                    bad += std::memcmp(t.dptr + i * step, t.t->data + 4 * i + 4 - step, step) != 0;
                }
                n += t.f32_bf16;
                saved += t.t->nbytes - t.bytes;
            }
        }
        const int layers = (int) pl.dev.layers.size();
        CHECK(n == (x == m.get() ? 0 : x == half.get() ? 2 * layers : 2 * layers - 2) && bad == 0,
              "%s: %d routers and gates in 16 bits, %d values are not the file's", name.c_str(), n, bad);
        CHECK(p0.dev_bytes[0] >= pl.dev_bytes[0] + saved - 256 * (uint64_t) n && (n == 0 || saved > 256 * (uint64_t) n),
              "%s: the plan saves %llu bytes of %llu", name.c_str(),
              (unsigned long long) (p0.dev_bytes[0] - pl.dev_bytes[0]), (unsigned long long) saved);
        for (int il = 0; il < layers; ++il) {
            const q4w_layer & L = pl.dev.layers[(size_t) il];
            for (const q4_wdesc * w : {&L.gate_inp, &L.shexp_gate_inp}) {
                const bool     is = x == half.get() || (x == most.get() && il != 1);
                const uint32_t ty = is ? q4::T_BF16 : q4::T_F32;
                CHECK(w->type == ty && w->f32_order == (is ? 1 : 0) && w->row_bytes == q4::row_bytes(ty, w->n_in),
                      "layer %d: the card's view has type %u, order %d, %llu bytes a row", il, w->type,
                      (int) w->f32_order, (unsigned long long) w->row_bytes);
            }
        }
        q4w_release(*ops, pl);
    }

    // whole runs: the usual start, then a card that gets smaller until it takes the small card's
    const int64_t V  = m->hp().n_vocab;
    go.n_ctx         = 512;
    go.n_seq_max     = 2;
    go.kv_type       = "f32";
    for (const q4::model * x : {half.get(), most.get()}) {
        for (const bool repeatable : {true, false}) {
            env_clear();
            setenv("Q4_EMU_DISCRETE", "1", 1);
            if (!repeatable) {  // (every row of the head as the CPU computes it: the card's fast ones round otherwise)
                setenv("MAYA_Q4_GPU_HEAD_HOST", "100", 1);
            }
            go.repeatable         = repeatable;
            go.vram_reserve       = 0;
            go.vram_reserve_given = false;
            auto usual = q4::make_gpu_backend(*x, go);
            CHECK(usual->info().description.find("in 16 bits") == std::string::npos,
                  "the usual start: routers in 16 bits");
            const run_out  ref  = run(*usual, p, 3, V);
            const uint64_t free = q4::make_gpu_dev_ops(go)->info(0).mem_free;
            usual.reset();
            go.vram_reserve_given = true;
            bool seen             = false;
            for (uint64_t cap = 256; cap > 0 && !seen; cap -= 8) {
                go.vram_reserve = free > (cap << 20) ? free - (cap << 20) : 0;
                auto b          = q4::make_gpu_backend(*x, go);
                if (b->info().description.find("small card") != std::string::npos) {
                    seen = true;
                    CHECK(b->info().description.find("routers in 16 bits") != std::string::npos,
                          "a small card: routers in 32 bits");
                    const run_out o = run(*b, p, 3, V);
                    CHECK(o.rows == ref.rows && o.toks == ref.toks,
                          "%s, routers in 16 bits, repeatable %d: rows differ (rel %.3e)", name.c_str(),
                          (int) repeatable, rel(o.rows, ref.rows));
                }
            }
            CHECK(seen, "%s: no small card's start", name.c_str());
        }
    }
    env_clear();
    unsetenv("Q4_EMU_DISCRETE");
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("routers in 16 bits, %s: ok\n", name.c_str());
}

// ---- pinned memory short of the drive ring (q4_expert_tiers' pin cap; as the WSL2 driver's limit, or a refused pin):
// the RAM tier's chunk goes back to the drive tier and the ring is pinned; then every selected expert's table entry
// and address hold its bytes, over two rounds of every layer (the ring's slots reused). A cap below one ring slot is
// refused with an error.
void test_ring_short() {
    std::unique_ptr<q4::model>  m = q4::model::load("bench/qwen4moe/q4tiny-full.gguf");
    q4::gpu_backend_options     go;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    const q4::hparams &         hp  = m->hp();
    const int64_t               k   = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
    q4w_options                 wo;
    wo.embd = 0;
    q4_mem_need need;
    need.fixed = 1 << 20;
    need.n_ctx = 512;
    need.t_cap = 1;
    q4_mem_knobs kn;
    kn.experts_vram_pct = 0;
    kn.experts_ram_pct  = 50;
    q4w_plan p;
    q4_mem_plan(*m, wo, ops->info(0), 0, 0, need, kn, p);
    q4w_upload(*ops, p);
    uint64_t ram = 0, slot = 0;  // the RAM tier's pinned bytes; one ring slot (one expert of every expert tensor)
    for (uint32_t il = 0; il < p.n_planned; ++il) {
        uint64_t lb = 0;
        for (const q4w_tensor & t : p.tensors) {
            lb += t.experts && t.slots && t.layer == (int) il ? (t.expert_bytes + 255) / 256 * 256 : 0;
        }
        for (q4w_tier t : p.host.layers[il].expert_tier) {
            ram += t == q4w_tier::ram ? lb : 0;
        }
        slot = std::max(slot, lb);
    }
    CHECK(ram > 0 && p.file_bytes > 0, "ring short: the plan has no RAM and drive tiers");
    try {
        const uint64_t  cap = ram + slot / 2;  // the RAM tier fits, then the ring does not
        q4_expert_tiers t(*ops, p, 1, {}, 1, cap);
        CHECK(t.n_vram() == 0 && t.n_ram() == 0 && t.has_drive() && t.ram_bytes() == 0 && t.pinned() <= cap,
              "ring short: %u in VRAM, %u in RAM, ring %llu bytes, %llu pinned (cap %llu)", t.n_vram(), t.n_ram(),
              (unsigned long long) t.ring_bytes(), (unsigned long long) t.pinned(), (unsigned long long) cap);
        const q4_launch       L{0, q4_queue_compute};
        int                   bad = 0;
        std::vector<uint64_t> tab(hp.n_expert);
        for (int round = 0; round < 2; ++round) {
            for (uint32_t il = 0; il < p.n_planned; ++il) {
                std::vector<int32_t> sel;
                for (int64_t j = 0; j < std::min<int64_t>(k, hp.n_expert); ++j) {
                    sel.push_back((int32_t) ((round * k + j) % hp.n_expert));
                }
                t.prepare(L, (int) il, sel.data(), (int64_t) sel.size());
                for (const q4w_tensor & x : p.tensors) {
                    if (!x.experts || x.layer != (int) il || x.dtable == nullptr) {
                        continue;
                    }
                    ops->copy(L, tab.data(), x.dtable, 8 * (size_t) hp.n_expert);
                    for (int32_t e : sel) {
                        const uint8_t * a = t.expert(x.dtable, e);
                        bad += tab[(size_t) e] != (uint64_t) (uintptr_t) a;
                        bad += std::memcmp(a, x.t->data + (uint64_t) e * x.expert_bytes, (size_t) x.expert_bytes) != 0;
                    }
                }
            }
        }
        CHECK(bad == 0, "ring short: %d table entries or experts differ from the file", bad);
    } catch (const std::exception & e) {
        CHECK(false, "ring short: %s", e.what());
    }
    bool threw = false;
    try {
        q4_expert_tiers t(*ops, p, 1, {}, 1, slot / 2);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "ring short: a pin cap below one ring slot is refused");
    q4w_release(*ops, p);
    std::printf("ring short: ok\n");
}

// the memory settings (environment knobs of q4_dev_tiers.h)
struct cfg {
    const char * name;
    const char * vram, * ram, * kv_ram;
    bool         profile, ram_tier, drive;
};
const cfg k_cfgs[] = {
    {"50% of the experts in VRAM, the rest in RAM", "50", nullptr, nullptr, false, true, false},
    {"30% in VRAM by the profile, RAM 50% of the rest, the drive, KV pages in RAM", "30", "50", "1", true, true, true},
    {"every expert on the drive", "0", "0", nullptr, false, false, true},
};
constexpr unsigned k_all = 7;

// The all-in-VRAM reference of each KV type of `plan` (Q8_0: also chunked = one step and restore = the first run,
// and the smoke bar against the F32 rows when F32 ran first), then the settings of its mask, each = the reference
// bit for bit.
void run_model(const std::string & name, const std::vector<std::pair<const char *, unsigned>> & plan) {
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    } catch (const std::exception & e) {
        CHECK(false, "%s: %s", name.c_str(), e.what());
        return;
    }
    const int64_t              V = m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 11);
    const int                  n_dec = 1;  // (the emulation is slow: one decode step after the prompt)
    std::printf("%s\n", name.c_str());
    const std::string  prof = "/tmp/q4tiers-" + name + "-" + std::to_string((long) getpid()) + ".txt";
    std::vector<float> f32_rows;
    for (const auto & kp : plan) {
        const char * kv = kp.first;
        env_clear();
        setenv("MAYA_Q4_EXPERT_PROFILE_OUT", prof.c_str(), 1);
        run_out ref;
        try {
            const auto t0 = std::chrono::steady_clock::now();
            auto       b  = make(*m, kv);
            CHECK(b->info().experts_ram == 0 && b->info().experts_vram == b->info().experts_total,
                  "%s %s: every expert in VRAM by default", name.c_str(), kv);
            ref = run(*b, p, n_dec, V);
            std::printf("  %s KV all in VRAM: %s (%.1f s)\n", kv, b->info().description.c_str(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            const std::vector<float> ref_p(ref.rows.begin(), ref.rows.begin() + (int64_t) p.size() * V);
            if (std::string(kv) == "q8") {  // chunked = one step; a restore inside the prompt = the first run
                const int32_t      s  = b->seq_new();
                std::vector<float> c5 = append(*b, s, p, q4::logits_mode::all, 5);
                CHECK(c5 == ref_p, "%s q8: steps of 5 differ from one step", name.c_str());
                b->seq_clear(s);
                q4::append_result ar;
                append(*b, s, std::vector<int32_t>(p.begin(), p.begin() + 7), q4::logits_mode::none, 0, {5}, &ar);
                CHECK(ar.snaps.size() == 1 && ar.snaps[0].pos == 5, "%s q8: snap_at", name.c_str());
                if (ar.snaps.size() == 1) {
                    b->seq_restore(s, ar.snaps[0].id);
                    const std::vector<float> r =
                        append(*b, s, std::vector<int32_t>(p.begin() + 5, p.end()), q4::logits_mode::all);
                    CHECK(r == std::vector<float>(ref_p.begin() + 5 * V, ref_p.end()), "%s q8: restored rows differ",
                          name.c_str());
                    b->rp_free(ar.snaps[0].id);
                }
                b->seq_free(s);
                if (!f32_rows.empty()) {
                    const double r = rel(ref.rows, f32_rows);
                    std::printf("  q8 vs f32 KV rows: rel %.3e\n", r);
                    CHECK(r <= 5e-1, "%s q8: rel %.3e from F32 KV, above the smoke bar", name.c_str(), r);
                }
            } else if (std::string(kv) == "f32") {
                f32_rows = ref.rows;
            }
        } catch (const std::exception & e) {
            CHECK(false, "%s %s KV: %s", name.c_str(), kv, e.what());
            continue;
        }
        unsetenv("MAYA_Q4_EXPERT_PROFILE_OUT");
        {  // the run's routing counts came out as a profile
            std::FILE * f = std::fopen(prof.c_str(), "rb");
            CHECK(f != nullptr, "%s: no profile written", name.c_str());
            if (f) {
                std::fclose(f);
            }
        }
        for (size_t ci = 0; ci < sizeof k_cfgs / sizeof k_cfgs[0]; ++ci) {
            const cfg & c = k_cfgs[ci];
            if (!(kp.second >> ci & 1u)) {
                continue;
            }
            env_clear();
            setenv("MAYA_Q4_GPU_EXPERTS_VRAM", c.vram, 1);
            if (c.ram) {
                setenv("MAYA_Q4_GPU_EXPERTS_RAM", c.ram, 1);
            }
            if (c.kv_ram) {
                setenv("MAYA_Q4_GPU_KV_RAM", c.kv_ram, 1);
            }
            if (c.profile) {
                setenv("MAYA_Q4_EXPERT_PROFILE", prof.c_str(), 1);
            }
            try {
                const auto               t0 = std::chrono::steady_clock::now();
                auto                     b  = make(*m, kv);
                const auto               t1 = std::chrono::steady_clock::now();
                const run_out            o  = run(*b, p, n_dec, V);
                const q4::backend_info & bi = b->info();
                const q4::backend_counters bc = b->counters();
                std::printf("  %s KV, %s: %s; ring lookups %llu hits %llu (%.1f s + %.1f s)\n", kv, c.name,
                            bi.description.c_str(), (unsigned long long) bc.expert_lookups,
                            (unsigned long long) bc.expert_hits, std::chrono::duration<double>(t1 - t0).count(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
                CHECK(o.rows == ref.rows && o.toks == ref.toks, "%s %s KV, %s: rows differ from all in VRAM (rel %.3e)",
                      name.c_str(), kv, c.name, rel(o.rows, ref.rows));
                CHECK(bi.experts_vram < bi.experts_total, "%s %s: every expert in VRAM", name.c_str(), c.name);
                CHECK(!c.ram_tier || bi.experts_ram > 0, "%s %s: no expert in RAM", name.c_str(), c.name);
                CHECK(!c.drive || (bc.expert_lookups > 0 && bi.description.find("drive") != std::string::npos),
                      "%s %s: the drive tier is not used", name.c_str(), c.name);
                CHECK(c.drive || bc.expert_lookups == 0, "%s %s: drive lookups", name.c_str(), c.name);
                CHECK(!c.kv_ram || bi.description.find("KV pages in RAM") != std::string::npos,
                      "%s %s: KV pages not in RAM", name.c_str(), c.name);
            } catch (const std::exception & e) {
                CHECK(false, "%s %s KV, %s: %s", name.c_str(), kv, c.name, e.what());
            }
        }
    }
    env_clear();
    std::remove(prof.c_str());
}

void test_auto_select_devices() {
    const uint64_t gib = 1ull << 30;
    auto mk = [&](int idx, uint64_t total_gib, int cc = 70, bool integrated = false) {
        q4_dev_info d;
        d.index      = idx;
        d.backend    = "cuda";
        d.mem_total  = total_gib * gib;
        d.mem_free   = total_gib * gib;
        d.cc         = cc;
        d.integrated = integrated;
        return d;
    };
    const uint64_t res = 512ull << 20;
    // 1) Fits GPU 0 -> single GPU unchanged
    {
        const std::vector<q4_dev_info> devs = {mk(0, 32), mk(1, 32)};
        const std::vector<int>         got  = q4_auto_select_devices(devs, 20 * gib, res);
        CHECK(got.size() == 1 && got[0] == 0, "auto_select: 20 GiB on 2x32 GiB should pick {0}");
    }
    // 2) Overflows GPU 0 (Q8 46 GiB need) -> picks {0, 1}
    {
        const std::vector<q4_dev_info> devs = {mk(0, 32), mk(1, 32)};
        const std::vector<int>         got  = q4_auto_select_devices(devs, 46 * gib, res);
        CHECK(got.size() == 2 && got[0] == 0 && got[1] == 1, "auto_select: 46 GiB on 2x32 GiB should pick {0,1}");
    }
    // 3) Mixed rig (3x 32 GiB + 1x 2 GiB display card at index 3): never picks the 2 GiB display card
    {
        const std::vector<q4_dev_info> devs = {mk(0, 32), mk(1, 32), mk(2, 32), mk(3, 2, 61)};
        const std::vector<int>         g2   = q4_auto_select_devices(devs, 46 * gib, res);
        CHECK(g2.size() == 2 && g2[0] == 0 && g2[1] == 1, "auto_select: 46 GiB on 3x32+2 should pick {0,1}");
        const std::vector<int> g3 = q4_auto_select_devices(devs, 120 * gib, res);
        CHECK(g3.size() == 3 && g3[0] == 0 && g3[1] == 1 && g3[2] == 2,
              "auto_select: 120 GiB on 3x32+2 should pick {0,1,2} and skip 2 GiB display card");
    }
    // 4) Discrete + integrated GPU: skips integrated card
    {
        const std::vector<q4_dev_info> devs = {mk(0, 24), mk(1, 64, 0, true)};
        const std::vector<int>         got  = q4_auto_select_devices(devs, 40 * gib, res);
        CHECK(got.size() == 1 && got[0] == 0, "auto_select: discrete+integrated should skip integrated card");
    }
    std::printf("auto_select: ok\n");
}

// Regression (#1869): FITQ batched prefill (`pf`) stays active when drive-tier experts are present, produces
// bit-exact prompt + decode rows vs all-in-VRAM, and keeps expert-profile pick counts single-counted.
void test_fitq_drive_prefill() {
    {  // Predicate checks: FITQ keeps batched prefill with has_drive=true; GGUF keeps !has_drive guard.
        const uint8_t * dummy_tab[1] = {nullptr};
        uint8_t         dummy_byte   = 0;
        q4_wdesc        fitq_tab{};
        fitq_tab.type    = q4::T_FITQ;
        fitq_tab.experts = dummy_tab;
        q4_wdesc gguf_contig{};
        gguf_contig.type = q4::T_Q8_0;
        gguf_contig.data = &dummy_byte;
        q4_wdesc gguf_tab{};
        gguf_tab.type    = q4::T_Q8_0;
        gguf_tab.experts = dummy_tab;

        CHECK(q4_dev_forward_moe_batched(12, true, true, fitq_tab),
              "fitq drive pf: FITQ with tables + has_drive must stay batched");
        CHECK(q4_dev_forward_moe_batched(12, true, false, fitq_tab),
              "fitq drive pf: FITQ with tables + !has_drive must stay batched");
        CHECK(!q4_dev_forward_moe_batched(8, true, true, fitq_tab),
              "fitq drive pf: T <= 8 must not take batched prefill");
        CHECK(!q4_dev_forward_moe_batched(12, false, true, fitq_tab),
              "fitq drive pf: prefill=false must not take batched prefill");
        CHECK(q4_dev_forward_moe_batched(12, true, false, gguf_contig),
              "fitq drive pf: contiguous GGUF without drive must stay batched");
        CHECK(!q4_dev_forward_moe_batched(12, true, true, gguf_contig),
              "fitq drive pf: contiguous GGUF with has_drive must keep guard");
        CHECK(!q4_dev_forward_moe_batched(12, true, false, gguf_tab),
              "fitq drive pf: GGUF with tables stays per-slot");
        CHECK(!q4_dev_forward_moe_batched(12, true, true, gguf_tab),
              "fitq drive pf: GGUF with tables + drive stays per-slot");
    }

    namespace fs = std::filesystem;
    const fs::path dir = fs::path("/tmp") / ("q4tiers-fitq-" + std::to_string((long) getpid()));
    const std::string prof = "/tmp/q4tiers-fitq-prof-" + std::to_string((long) getpid()) + ".txt";
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::remove(prof.c_str());

    q4t::tiny_fitq_opts fo;
    fo.n_layers = 2;
    fo.n_expert = 8;
    fo.n_used   = 2;
    fo.idx_dim  = 32;  // multiple of 32 for Q8_0 KV
    fo.mtp      = false;
    const std::string mdir = q4t::make_tiny_fitq(dir, fo);
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load(mdir);
    } catch (const std::exception & e) {
        CHECK(false, "fitq drive pf: load failed: %s", e.what());
        fs::remove_all(dir, ec);
        return;
    }

    const int64_t              V = m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 17);
    const int                  n_dec = 1;
    auto make_pf = [&]() {
        q4::gpu_backend_options go;
        go.n_ctx      = 512;
        go.n_seq_max  = 2;
        go.n_ubatch   = 64;
        go.kv_type    = "q8";
        go.prefill    = 1;
        go.repeatable = false;
        return q4::make_gpu_backend(*m, go);
    };

    auto sum_profile = [&](const std::string & path) -> std::vector<uint64_t> {
        std::vector<uint64_t> sums((size_t) fo.n_layers, 0);
        std::ifstream f(path);
        std::string tag;
        uint64_t np = 0, ne = 0;
        if (!(f >> tag >> np >> ne) || tag != "q4-expert-profile") {
            return {};
        }
        uint32_t il = 0, ex = 0;
        uint64_t cnt = 0;
        while (f >> il >> ex >> cnt) {
            if (il < sums.size()) {
                sums[il] += cnt;
            }
        }
        return sums;
    };

    env_clear();
    run_out ref;
    try {
        auto b = make_pf();
        CHECK(b->info().experts_ram == 0 && b->info().experts_vram == b->info().experts_total,
              "fitq drive pf: ref must hold every expert in VRAM");
        ref = run(*b, p, n_dec, V);
    } catch (const std::exception & e) {
        CHECK(false, "fitq drive pf: ref failed: %s", e.what());
        fs::remove_all(dir, ec);
        return;
    }

    struct fcfg {
        const char * name;
        const char * vram;
        const char * ram;
        const char * kv_ram;
        bool         expect_ram;
    };
    const fcfg cases[] = {
        {"mixed VRAM+RAM+drive + KV in RAM", "25", "50", "1", true},
        {"all on drive", "0", "0", nullptr, false},
    };
    const uint64_t expect_picks = (uint64_t) (p.size() + (size_t) n_dec) * (uint64_t) fo.n_used;
    for (const fcfg & c : cases) {
        env_clear();
        std::remove(prof.c_str());
        setenv("MAYA_Q4_GPU_EXPERTS_VRAM", c.vram, 1);
        setenv("MAYA_Q4_GPU_EXPERTS_RAM", c.ram, 1);
        if (c.kv_ram) {
            setenv("MAYA_Q4_GPU_KV_RAM", c.kv_ram, 1);
        }
        setenv("MAYA_Q4_EXPERT_PROFILE_OUT", prof.c_str(), 1);
        try {
            auto                     b  = make_pf();
            const run_out            o  = run(*b, p, n_dec, V);
            const q4::backend_info & bi = b->info();
            const q4::backend_counters bc = b->counters();
            CHECK(o.rows == ref.rows && o.toks == ref.toks,
                  "fitq drive pf (%s): rows differ from all-in-VRAM (rel %.3e)", c.name, rel(o.rows, ref.rows));
            CHECK(bi.experts_vram + bi.experts_ram < bi.experts_total && bc.expert_lookups > 0 &&
                      bi.description.find("drive") != std::string::npos,
                  "fitq drive pf (%s): drive tier not exercised", c.name);
            CHECK(c.expect_ram ? (bi.experts_ram > 0) : (bi.experts_ram == 0),
                  "fitq drive pf (%s): unexpected RAM expert count %llu", c.name, (unsigned long long) bi.experts_ram);
            b.reset();
            const std::vector<uint64_t> sums = sum_profile(prof);
            CHECK(sums.size() == (size_t) fo.n_layers, "fitq drive pf (%s): missing profile", c.name);
            for (size_t il = 0; il < sums.size(); ++il) {
                CHECK(sums[il] == expect_picks,
                      "fitq drive pf (%s): layer %zu picks %llu != %llu (double/missed count)",
                      c.name, il, (unsigned long long) sums[il], (unsigned long long) expect_picks);
            }
        } catch (const std::exception & e) {
            CHECK(false, "fitq drive pf (%s): %s", c.name, e.what());
        }
    }

    env_clear();
    std::remove(prof.c_str());
    fs::remove_all(dir, ec);
    std::printf("fitq drive prefill: ok\n");
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    env_clear();
    if (argc > 1 && (std::string(argv[1]) == "--window" || std::string(argv[1]) == "--ahead" ||
                     std::string(argv[1]) == "--picks")) {
        return window_main(argc, argv);
    }
    test_budget();
    test_auto_select_devices();
    test_kv_place();
    try {
        test_head_host_plan();
        test_head_host_run("q4tiny-full");
        test_small_cuts("q4tiny-sparse");
        test_set_aside("q4tiny-sparse");
        test_dense_q6("q4tiny-conv-Q8_0");
        test_dense_q6("q4tiny-wide-Q8_0");
        test_f32_as_bf16("q4tiny-full");
    } catch (const std::exception & e) {
        CHECK(false, "head rows on the CPU: %s", e.what());
    }
    if (std::getenv("Q4T_HEAD_HOST_ONLY") != nullptr) {
        return g_fail ? 1 : 0;
    }
    test_ring_short();
    test_fitq_drive_prefill();
    if (argc > 1) {  // the models named; Q4T_QUICK=1: Q8_0 KV and its combined setting only (the sanitizer runs)
        const bool quick = std::getenv("Q4T_QUICK") != nullptr;
        for (int i = 1; i < argc; ++i) {
            if (quick) {
                run_model(argv[i], {{"q8", 2u}});
            } else {
                run_model(argv[i], {{"f32", k_all}, {"q8", k_all}});
            }
        }
    } else {  // (the emulation is slow) F32 KV with every setting on q4tiny-full; Q8_0 KV on q4tiny-sparse (pools)
        run_model("q4tiny-full", {{"f32", k_all}});
        run_model("q4tiny-sparse", {{"f32", 0u}, {"q8", 6u}});
    }
    std::printf("test_tiers: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
