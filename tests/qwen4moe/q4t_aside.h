// Project Maya - qwen4moe
//
// q4t_aside.h: a sequence set aside in the GPU backend (q4_backend.h, seq_park), where its KV pages lie in RAM. What
// comes back is the state that it had, byte for byte (seq_write), whatever ran in between, with its restore points and
// the rows that follow, also when other sequences needed its pages. With the pages in VRAM the backend says that it
// cannot. For the emulation (gpu/test_tiers.cpp: a page a sequence, as it is slow) and for a card
// (gpu_real/q4_real_aside.cpp: several pages).

#pragma once

#include "q4_backend.h"
#include "q4_model.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace q4t {

struct aside_sizes {
    int64_t          n_ctx;    // of a sequence; there are three, and the pages are for three of this length
    std::vector<int> lengths;  // of the sequences set aside one at a time
    int              a, b, c;  // two set aside together, and the three that then take all pages
};

struct aside_report {
    int  checks = 0, fails = 0;
    void check(bool ok, const std::string & what) {
        ++checks;
        if (!ok) {
            ++fails;
            std::fprintf(stderr, "FAIL set aside, %s\n", what.c_str());
        }
    }
};

inline std::vector<int32_t> aside_tokens(int n, uint32_t vocab, uint64_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             s = seed * 2654435761ull + 12345;
    for (int32_t & x : t) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        x = (int32_t) ((s >> 33) % vocab);
    }
    return t;
}

// `file`: a tiny model. Sets MAYA_Q4_GPU_KV_RAM and takes it back.
inline void aside_cases(const std::string & file, const aside_sizes & z, aside_report & rep) {
    std::unique_ptr<q4::model> m = q4::model::load(file);
    const uint32_t             V = (uint32_t) m->hp().n_vocab;
    q4::gpu_backend_options    go;
    go.n_ctx        = z.n_ctx;
    go.n_seq_max    = 3;
    go.kv_type      = "f16";
    go.repeatable   = true;
    go.mtp          = m->has_mtp();
    const auto toks = [&](int n, uint64_t seed) { return aside_tokens(n, V, seed); };
    // at: the first token's position (0: the sequence's next one); point: a restore point's length, its number in rp
    const auto run  = [](q4::backend & b, int32_t s, const std::vector<int32_t> & t, int32_t at = 0, int64_t point = 0,
                        int32_t * rp = nullptr) {
        q4::seq_input        in;
        std::vector<int32_t> pos;
        for (int32_t i = 0; at > 0 && i < (int32_t) t.size(); ++i) {
            pos.push_back(at + i);
        }
        in.n      = (int64_t) t.size();
        in.tokens = t.data();
        in.pos    = pos.empty() ? nullptr : pos.data();
        std::vector<float> row;
        q4::append_options o;
        o.logits     = q4::logits_mode::last;
        o.logits_out = &row;
        if (rp) {
            o.snap_at = {point};
        }
        const q4::append_result r = b.append(s, in, o);
        if (rp) {
            *rp = r.snaps.empty() ? -1 : r.snaps[0].id;
        }
        return row;
    };
    const auto bytes = [](const q4::backend & b, int32_t s) {
        std::vector<uint8_t> x;
        b.seq_write(s, x);
        return x;
    };

    unsetenv("MAYA_Q4_GPU_KV_RAM");
    {
        auto          b = q4::make_gpu_backend(*m, go);
        const int32_t s = b->seq_new();
        run(*b, s, toks(7, 1));
        const auto was = bytes(*b, s);
        rep.check(!b->parks() && b->seq_park(s) == -1 && bytes(*b, s) == was,
                  "the pages in VRAM: it should say that it cannot");
    }
    setenv("MAYA_Q4_GPU_KV_RAM", "1", 1);
    auto b = q4::make_gpu_backend(*m, go);
    unsetenv("MAYA_Q4_GPU_KV_RAM");
    const int32_t s = b->seq_new(), s2 = b->seq_new(), fresh = b->seq_new();
    const auto    as_fresh = [&](const std::vector<int32_t> & t, const std::vector<float> * rows,
                              const std::string & what, int32_t at = 0) {
        b->seq_clear(fresh);
        const std::vector<float> r = run(*b, fresh, t, at);
        rep.check(bytes(*b, s) == bytes(*b, fresh), what + ": not a new sequence's state");
        rep.check(!rows || *rows == r, what + ": not a new sequence's row");
    };
    const auto throws = [&](int32_t of, int32_t id) {
        try {
            b->seq_unpark(of, id);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    rep.check(b->parks() && b->seq_park(s) == -1, "an empty sequence: there is nothing to set aside");
    for (const int n : z.lengths) {
        const std::string          name = std::to_string(n) + " tokens, ";
        std::vector<int32_t>       t    = toks(n, 40 + (uint64_t) n);
        const std::vector<int32_t> other = toks(9, 7), more = toks(3, 8);
        b->seq_clear(s);
        int32_t rp = -1;
        run(*b, s, t, 0, (n + 1) / 2, &rp);
        const auto    was = bytes(*b, s);
        const int32_t id  = b->seq_park(s);
        rep.check(id >= 0 && b->seq_len(s) == 0 && b->park_bytes(id) > 0, name + "not set aside");
        const std::vector<float> between = run(*b, s, other, 200);  // (cells at later positions than those of t)
        as_fresh(other, &between, name + "what ran in between", 200);
        b->seq_unpark(s, id);
        rep.check(bytes(*b, s) == was, name + "another state came back");
        rep.check(b->park_bytes(id) == 0 && throws(fresh, id), name + "its number is still in use");
        std::vector<int32_t> all = t;
        all.insert(all.end(), more.begin(), more.end());
        const std::vector<float> on = run(*b, s, more);
        as_fresh(all, &on, name + "going on");
        rep.check(rp >= 0, name + "no restore point");
        b->seq_restore(s, rp);
        b->rp_free(rp);
        t.resize((size_t) (n + 1) / 2);
        as_fresh(t, nullptr, name + "a restore point from before");
    }

    // two set aside, then every page needed: they move out of theirs, the first one for a prompt, the second for a copy
    b->seq_clear(fresh);
    b->seq_clear(s);
    run(*b, s, toks(z.a, 60));
    const auto    was_a = bytes(*b, s);
    const int32_t id_a  = b->seq_park(s);
    run(*b, s, toks(z.b, 61));
    const auto    was_b = bytes(*b, s);
    const int32_t id_b  = b->seq_park(s);
    run(*b, s, toks(z.c, 62));
    const auto was_c = bytes(*b, s);
    run(*b, s2, toks(z.c, 62));
    b->seq_copy(s, fresh);
    rep.check(bytes(*b, s) == was_c && bytes(*b, s2) == was_c && bytes(*b, fresh) == was_c,
              "sequences that took the pages of others");
    rep.check(throws(s, 12345) && bytes(*b, s) == was_c, "a number that is nobody's");
    b->seq_unpark(s2, id_b);
    rep.check(bytes(*b, s2) == was_b, "the second of two came back otherwise");
    b->seq_unpark(s, id_a);
    rep.check(bytes(*b, s) == was_a, "the first of two came back otherwise");

    // given up: its memory is free again, and its pages are
    const uint64_t held = b->memory().sequences;
    const int32_t  id_c = b->seq_park(fresh);
    rep.check(b->memory().sequences >= held, "memory() does not count it");
    b->park_free(id_c);
    b->park_free(id_c);
    rep.check(b->memory().sequences < held && b->park_bytes(id_c) == 0, "given up, and memory() still counts it");
    b->seq_read(fresh, was_c.data(), was_c.size());
    b->seq_copy(fresh, s);
    b->seq_copy(fresh, s2);
    rep.check(bytes(*b, s) == was_c && bytes(*b, s2) == was_c, "sequences on pages that were given up");
}

}  // namespace q4t
