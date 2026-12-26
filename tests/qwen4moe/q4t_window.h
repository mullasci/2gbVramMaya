// Project Maya - qwen4moe
//
// q4t_window.h: drafting on a card without room, in the GPU backend: verify windows that note what each draft changes
// in the recurrent state (q4a_gdn_log, MAYA_Q4_GPU_WINDOW_LOG) and the drafts of an MTP block whose output head is
// shared with the CPU (MAYA_Q4_GPU_HEAD_HOST). For the emulation (gpu/test_tiers.cpp) and for a card
// (gpu_real/q4_real_window.cpp).
//   windows  the same calls to a backend that keeps whole states and to one that keeps notes: the same rows, drafts and
//            states, byte for byte, for every length of the window and of what is kept of it, and when something else
//            than window_keep comes after the window: a step, one of another sequence, a copy, a restore point, the
//            state as bytes, a sequence set aside, a restore, a new start of the sequence
//   drafts   with --repeatable the same drafts and probabilities whatever rows of the head the CPU has; without, the
//            same for every share of the CPU. A window's rows do not depend on it either

#pragma once

#include "q4_backend.h"
#include "q4_model.h"
#include "q4t_aside.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace q4t {

struct window_run {  // what a script of calls left behind
    std::vector<std::vector<float>>   rows;
    std::vector<std::vector<int32_t>> drafts;
    std::vector<std::vector<uint8_t>> states;
    std::vector<std::string>          what;  // of a state
    std::string                       said;
};

inline std::vector<float> window_step(q4::backend & b, int32_t s, const std::vector<int32_t> & t, bool window) {
    q4::seq_input in;
    in.n      = (int64_t) t.size();
    in.tokens = t.data();
    std::vector<float> rows;
    q4::append_options o;
    o.logits        = q4::logits_mode::all;
    o.logits_out    = &rows;
    o.verify_window = window;
    b.append(s, in, o);
    return rows;
}

inline void window_script(q4::backend & b, const std::vector<int32_t> & t, int cap, window_run & r) {
    r.said           = b.info().description;
    const int32_t s = b.seq_new(), o = b.seq_new();
    size_t        at = 0;
    const auto    next = [&](int n) {
        std::vector<int32_t> x;
        for (int i = 0; i < n; ++i) {
            x.push_back(t[at++ % t.size()]);
        }
        return x;
    };
    const auto state = [&](int32_t q, const std::string & what) {
        std::vector<uint8_t> x;
        b.seq_write(q, x);
        r.states.push_back(std::move(x));
        r.what.push_back(what);
    };
    const auto draft = [&](int32_t q) {
        std::vector<int32_t> d;
        std::vector<float>   p;
        b.draft_p(q, t[at % t.size()], 3, 0.0f, d, p);
        r.drafts.push_back(d);
        r.rows.push_back(p);
    };
    r.rows.push_back(window_step(b, s, next(11), false));
    r.rows.push_back(window_step(b, o, next(6), false));
    for (int n = 2; n <= cap; ++n) {
        for (int keep = 1; keep <= n; ++keep) {
            if (n > 4 && (n < cap || (keep != 1 && keep != 2 && keep != cap / 2 && keep < cap - 1))) {
                continue;  // (of longer windows than four only the longest, and a few ends)
            }
            const std::string w    = std::to_string(keep) + " of " + std::to_string(n) + " kept";
            const int64_t     len0 = b.seq_len(s);
            r.rows.push_back(window_step(b, s, next(n), true));
            b.window_keep(s, len0 + keep);
            draft(s);
            if ((n + keep) % 2 == 0) {  // (the others go on without a look at the state)
                state(s, w);
            }
        }
    }
    state(s, "after all windows");
    // the window is left open: all of its inputs stay, whatever comes next
    r.rows.push_back(window_step(b, s, next(cap), true));
    r.rows.push_back(window_step(b, s, next(1), false));
    state(s, "a step after an open window");
    r.rows.push_back(window_step(b, s, next(cap), true));
    r.rows.push_back(window_step(b, o, next(2), true));
    b.window_keep(o, b.seq_len(o) - 1);
    state(s, "another sequence's window after an open one");
    state(o, "that sequence");
    r.rows.push_back(window_step(b, s, next(2), true));
    b.seq_copy(s, o);
    state(o, "a copy of a sequence with an open window");
    r.rows.push_back(window_step(b, s, next(cap), true));
    const q4::restore_point rp = b.rp_take(s);
    r.rows.push_back(window_step(b, s, next(cap), true));
    b.seq_restore(s, rp.id);
    state(s, "restored over an open window");
    r.rows.push_back(window_step(b, s, next(1), false));
    b.rp_free(rp.id);
    r.rows.push_back(window_step(b, s, next(cap), true));
    if (b.parks()) {
        const int32_t id = b.seq_park(s);
        r.rows.push_back(window_step(b, s, next(3), false));
        b.seq_unpark(s, id);
    }
    state(s, "set aside with an open window");
    r.rows.push_back(window_step(b, s, next(cap), true));
    b.seq_clear(s);
    r.rows.push_back(window_step(b, s, next(4), false));
    state(s, "a new start over an open window");
    for (int i = 0; i < 40; ++i) {  // (so many that each row of the head is among the likeliest of some draft)
        draft(s);
        ++at;
    }
}

// `file`: a tiny model with GDN layers. Sets the variables above, and takes them back.
inline void window_cases(const std::string & file, aside_report & rep, bool quick = false) {
    std::unique_ptr<q4::model> m = q4::model::load(file);
    const std::vector<int32_t> t = aside_tokens(97, (uint32_t) m->hp().n_vocab, 77);
    q4::gpu_backend_options    go;
    go.n_ctx     = 256;
    go.n_seq_max = 2;
    go.kv_type   = "f16";
    go.mtp       = m->has_mtp();
    const auto run = [&](const char * log, const char * head, const char * kv_ram, int cap) {
        const std::pair<const char *, const char *> env[] = {{"MAYA_Q4_GPU_WINDOW_LOG", log},
                                                             {"MAYA_Q4_GPU_HEAD_HOST", head},
                                                             {"MAYA_Q4_GPU_KV_RAM", kv_ram}};
        for (const auto & e : env) {
            *e.second ? setenv(e.first, e.second, 1) : unsetenv(e.first);
        }
        go.verify_window = cap;
        window_run r;
        auto       b = q4::make_gpu_backend(*m, go);
        for (const auto & e : env) {
            unsetenv(e.first);
        }
        window_script(*b, t, b->info().verify_window, r);
        return r;
    };
    const auto same = [&](const window_run & a, const window_run & b, const std::string & what) {
        rep.check(a.rows == b.rows, what + ": other rows");
        rep.check(a.drafts == b.drafts, what + ": other drafts");
        rep.check(a.states.size() == b.states.size(), what + ": not as many states");
        for (size_t i = 0; i < a.states.size() && i < b.states.size(); ++i) {
            rep.check(a.states[i] == b.states[i], what + ": another state, " + a.what[i]);
        }
    };
    int heads = 0;
    for (const bool repeatable : {false, true}) {
        if (!repeatable && m->hp().n_ff_exp[0] % 32 != 0) {
            continue;  // (the fast kernels have no such rows)
        }
        go.repeatable       = repeatable;
        const std::string r = repeatable ? ", --repeatable" : "";
        for (const int cap : {4, 9}) {  // (up to 8 inputs a step's fast kernels, then the canonical ones)
            if (cap == 9 && (quick || repeatable)) {
                continue;
            }
            const window_run whole = run("0", "", "1", cap);
            same(whole, run("1", "", "1", cap), "notes, windows of " + std::to_string(cap) + r);
        }
        if (m->w().output_tied || m->hp().n_vocab < 256) {
            continue;
        }
        rep.check(m->w().mtp_output == m->w().output, "a model whose MTP block shares the head is expected");
        ++heads;
        const window_run ref = run("1", repeatable ? "" : "1", "1", 4);
        for (const char * pct : {"1", "50", "100"}) {
            if (std::string(pct) == "1" ? !repeatable : quick && std::string(pct) == "100") {
                continue;
            }
            const window_run h = run("1", pct, "1", 4);
            rep.check(h.said.find("on the CPU") != std::string::npos, "no rows of the head on the CPU");
            same(ref, h, std::string("the CPU has ") + pct + "% of the head" + r);
        }
        if (go.mtp) {
            size_t n = 0;
            for (const auto & d : ref.drafts) {
                n += d.size();
            }
            rep.check(n > 0, "the MTP block drafts nothing");
        }
    }
    rep.check(heads > 0, "no head was shared with the CPU: not tested");
}

}  // namespace q4t
