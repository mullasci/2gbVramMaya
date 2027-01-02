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
//   ahead    an answer written with one draft a step, with and without append_options::draft_next, which lets the
//            backend begin a draft before its token is known: the same rows, drafts and states, byte for byte, whether
//            it guessed right or not, and when something else comes while the draft is under way
//   picks    the likeliest ids and the top lists that the backend keeps while it computes the rows of a shared head
//            (append_options::argmax_out and top_out): those of the whole rows, and the same drafts and states, for
//            every kind of step, with drafts begun ahead, and when a logit is not finite

#pragma once

#include "q4_backend.h"
#include "q4_model.h"
#include "q4t_aside.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace q4t {

struct window_run {  // what a script of calls left behind
    std::vector<std::vector<float>>   rows, probs;  // (probs: of the drafts)
    std::vector<std::vector<int32_t>> drafts;
    std::vector<std::vector<uint8_t>> states;
    std::vector<std::string>          what;  // of a state
    std::string                       said;
    uint64_t                          page_ends = 0, begun_there = 0;  // of ahead_script: steps to a page's end
    uint64_t                          refused = 0, begun_refused = 0;  // ... and drafts that the card's rows refuse
    std::vector<int32_t>              text, likeliest;                 // ... and the tokens that it took from rows
};

// picks: -1: the rows; 0: the likeliest id of each row (argmax_out) in place of it; k: its best k (top_out), each a
// logit and an id, or the rows where there are no lists
inline std::vector<float> window_append(q4::backend & b, int32_t s, const std::vector<int32_t> & t,
                                        q4::append_options o, int picks) {
    q4::seq_input in;
    in.n      = (int64_t) t.size();
    in.tokens = t.data();
    std::vector<float>         rows;
    std::vector<int32_t>       ids;
    std::vector<q4::top_logit> top;
    if (picks == 0) {
        o.argmax_out = &ids;
    } else {
        o.logits_out = &rows;
        o.top_out    = picks > 0 ? &top : nullptr;
        o.top_k      = std::max(0, picks);
    }
    b.append(s, in, o);
    if (!top.empty() && !rows.empty()) {
        throw q4::error("both top lists and rows");
    }
    for (const q4::top_logit & x : top) {
        rows.push_back(x.v);
        rows.push_back((float) x.id);
    }
    rows.insert(rows.end(), ids.begin(), ids.end());
    return rows;
}

// What window_append is to give for these rows, in one step
inline std::vector<float> picks_of(const std::vector<float> & rows, size_t V, int picks) {
    std::vector<float> out;
    for (size_t at = 0; picks >= 0 && at < rows.size(); at += V) {
        std::vector<q4::top_logit> l;
        bool                       finite = true;
        for (size_t i = 0; i < V; ++i) {
            l.push_back({rows[at + i], (int32_t) i});
            finite = finite && std::isfinite(rows[at + i]);
        }
        if (picks > 0 && (!finite || rows.size() > 8 * V)) {
            return rows;  // (lists only when all is finite, and of no more rows than go at once)
        }
        if (finite) {
            std::sort(l.begin(), l.end(), [](const q4::top_logit & a, const q4::top_logit & b) {
                return a.v > b.v || (a.v == b.v && a.id < b.id);
            });
        }
        for (int j = 0; j < picks; ++j) {
            out.push_back(l[(size_t) j].v);
            out.push_back((float) l[(size_t) j].id);
        }
        if (picks == 0) {
            out.push_back(finite ? (float) l[0].id : -1.0f);
        }
    }
    return picks < 0 ? rows : out;
}

inline int turn_picks(size_t i) { return i % 2 == 0 ? 0 : 20; }  // of ahead_script's i-th rows

inline std::vector<float> window_step(q4::backend & b, int32_t s, const std::vector<int32_t> & t, bool window,
                                      bool draft_next = false, int picks = -1) {
    q4::append_options o;
    o.logits        = t.size() == 1 ? q4::logits_mode::last : q4::logits_mode::all;
    o.verify_window = window;
    o.draft_next    = draft_next;
    return window_append(b, s, t, o, picks);
}

inline void window_same(const window_run & a, const window_run & b, const std::string & what, aside_report & rep) {
    rep.check(a.rows == b.rows, what + ": other rows");
    rep.check(a.probs == b.probs, what + ": other probabilities of the drafts");
    rep.check(a.drafts == b.drafts, what + ": other drafts");
    rep.check(a.states.size() == b.states.size(), what + ": not as many states");
    for (size_t i = 0; i < a.states.size() && i < b.states.size(); ++i) {
        rep.check(a.states[i] == b.states[i], what + ": another state, " + a.what[i]);
    }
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
        r.probs.push_back(p);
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

// An answer in 26 steps, each token the likeliest. The drafts to check are mostly those tokens and now and then others,
// and the drafter's own are only noted: a tiny model's would hardly ever be right.
// lead: a run with rows, of which this one is to take the same tokens, and to have ids and top lists by turns.
inline void ahead_script(q4::backend & b, const std::vector<int32_t> & t, int n_prompt, bool hint, window_run & r,
                         const window_run * lead = nullptr) {
    r.said           = b.info().description;
    const size_t  V = b.info().n_vocab;
    const int32_t s = b.seq_new(), o = b.seq_new();
    // the likeliest token of a row, and of its first `among`: with the card's rows what a draft is begun with
    const auto    best = [&](const std::vector<float> & rows, size_t row, size_t among = 0) {
        if (lead != nullptr) {
            r.likeliest.push_back(lead->likeliest.at(r.likeliest.size()));
        } else {
            const auto at = rows.begin() + (ptrdiff_t) (row * V);
            r.likeliest.push_back((int32_t) (std::max_element(at, at + (ptrdiff_t) (among > 0 ? among : V)) - at));
        }
        return r.likeliest.back();
    };
    const auto    step = [&](int32_t q, const std::vector<int32_t> & x, bool window, bool draft_next = false) {
        return window_step(b, q, x, window, draft_next, lead != nullptr ? turn_picks(r.rows.size()) : -1);
    };
    const size_t card_at = r.said.find("output head: ");
    const size_t card    = card_at == std::string::npos ? V : (size_t) std::atoi(r.said.c_str() + card_at + 13);
    const auto state = [&](const std::string & what) {
        std::vector<uint8_t> x;
        b.seq_write(s, x);
        r.states.push_back(std::move(x));
        r.what.push_back(what);
    };
    const auto draft = [&](int32_t tok, int n) {
        std::vector<int32_t> d;
        std::vector<float>   p;
        b.draft_p(s, tok, n, 0.0f, d, p);
        r.drafts.push_back(d);
        r.probs.push_back(p);
    };
    const auto noted = [&](std::vector<float> rows) {
        r.rows.push_back(std::move(rows));
        return r.rows.back();
    };
    std::vector<int32_t> prompt;
    for (int i = 0; i < n_prompt; ++i) {
        prompt.push_back(t[(size_t) i % t.size()]);
    }
    const std::vector<float> first = noted(step(s, prompt, false));
    std::vector<int32_t> &   text  = r.text;  // what the model writes, a token at a time
    text.push_back(best(first, prompt.size() - 1));
    b.seq_copy(s, o);
    while (text.size() < 48) {
        text.push_back(best(step(o, {text.back()}, false), 0));
    }
    int32_t pending = text[0];
    for (int i = 0, at = 0; i < 26; ++i) {  // at: tokens of the text before the pending one, while it is the text's
        if (i % 9 == 4) {
            draft((pending + 1) % (int32_t) V, 1);  // the draft after another token than the likeliest
        }
        if (i % 13 == 6) {
            draft(pending, 3);
        }
        if (i % 7 != 5) {  // (else the step after a hint asks for no draft)
            draft(pending, 1);
        }
        const bool    on   = at >= 0 && (size_t) at + 3 < text.size() && text[(size_t) at] == pending;
        const int32_t next = on ? text[(size_t) at + 1] : t[(size_t) i % t.size()];
        std::vector<int32_t> in = {pending};
        const int64_t        len0 = b.seq_len(s);
        // One token a step up to the end of a page of the KV memory (256 cells): a draft begun there would need the
        // next one. A wrong draft to check now is another token of the card's rows, now one of the CPU's.
        if (i % 4 != 3 && (len0 < 252 || len0 >= 256)) {
            in.push_back(i % 8 == 2 ? (int32_t) V - 1 - i : i % 8 == 6 ? (next + 1) % (int32_t) V : next);
            if (i % 10 == 8) {
                in.push_back(on ? text[(size_t) at + 2] : next);
            }
        }
        const uint64_t           begun = b.counters().drafts_begun;
        const std::vector<float> rows  = noted(step(s, in, in.size() > 1, hint));
        size_t                   keep  = 1;
        if (in.size() > 1 && in[1] < (int32_t) card && best(rows, 0, card) != in[1]) {
            ++r.refused;  // (the text will not go on after it: a draft begun here would be for nothing)
            r.begun_refused += b.counters().drafts_begun - begun;
        }
        if (b.seq_len(s) % 256 == 0) {
            ++r.page_ends;
            r.begun_there += b.counters().drafts_begun - begun;
        }
        while (keep < in.size() && best(rows, keep - 1) == in[keep]) {
            ++keep;
        }
        pending = best(rows, keep - 1);
        if (in.size() > 1) {
            b.window_keep(s, len0 + (int64_t) keep);
        }
        at = on ? at + (int) keep : -1;
        if (keep < in.size()) {  // a refused draft: what was begun after it all is not what follows here
            draft(best(rows, in.size() - 1, card), 1);
        }
        if (i % 5 == 1) {
            state("after step " + std::to_string(i) + " of the answer");
        }
        if (i % 11 == 7) {
            noted(step(o, {pending}, false, hint));  // another sequence's step comes first
        }
        if (i == 12 || i == 16) {  // the sequence is another one at the same length: its drafts are its own
            const q4::restore_point rp = b.rp_take(s);
            noted(step(s, {next, pending}, false, hint));
            b.seq_restore(s, rp.id);
            b.rp_free(rp.id);
        }
        if (i == 20) {
            b.seq_copy(o, s);
            pending = text[40];
            at      = -1;
        }
    }
    state("the end of the answer");
    noted(step(s, {pending}, false, hint));
    b.seq_clear(s);
    noted(step(s, {prompt[0], prompt[1], prompt[2]}, false));
    state("a new start with a draft under way");
    // another text of the same length takes the place of this one, and the draft asked for is the one under way
    b.seq_clear(o);
    noted(step(o, {t[20], t[21], t[22], t[23]}, false));
    std::vector<uint8_t> other;
    b.seq_write(o, other);
    const auto begin = [&](const std::vector<int32_t> & x) {  // (four tokens too)
        b.seq_clear(s);
        noted(step(s, {x[0], x[1], x[2]}, false));
        return best(noted(step(s, {x[3]}, false, hint)), 0, card);
    };
    for (const bool copied : {true, false}) {
        const int32_t tok = begin(prompt);
        copied ? b.seq_copy(o, s) : b.seq_read(s, other.data(), other.size());
        draft(tok, 1);
        state("another text over a draft under way");
    }
    // a text of the vocabulary's first tokens alone: after it a draft asks for less of the head (choose_draft_vocab)
    // than the card has
    int32_t early = -1;
    for (int32_t k = 0; k < 90 && early < 0; ++k) {
        const int32_t tok = begin({11, 12, 13, 14 + k});
        early             = tok < 128 ? tok : -1;
    }
    draft(early, 1);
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
        window_same(a, b, what, rep);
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

// The same for drafts begun ahead. `file`: a tiny model with an MTP block and a head of its own.
inline void ahead_cases(const std::string & file, aside_report & rep) {
    std::unique_ptr<q4::model> m = q4::model::load(file);
    const std::vector<int32_t> t = aside_tokens(97, (uint32_t) m->hp().n_vocab, 78);
    q4::gpu_backend_options    go;
    go.n_ctx         = 512;
    go.n_seq_max     = 2;
    go.kv_type       = "f16";
    go.mtp           = true;
    go.verify_window = 4;
    struct one {
        const char * pct;  // the CPU's share of the head: the greater, the more often the likeliest token is its
        int          n_prompt;
        bool         repeatable;
    };
    std::vector<one> cases = {{"20", 11, true}, {"60", 11, false}, {"20", 11, false}};
    if (m->hp().n_ff_exp[0] % 32 != 0) {  // (the fast kernels have no such rows)
        cases = {{"20", 11, true}, {"60", 245, true}};  // the second goes on into a new page of the KV memory
    }
    for (const one & c : cases) {
        go.repeatable = c.repeatable;
        window_run r[2];
        for (const bool hint : {false, true}) {
            setenv("MAYA_Q4_GPU_WINDOW_LOG", "1", 1);
            setenv("MAYA_Q4_GPU_HEAD_HOST", c.pct, 1);
            setenv("MAYA_Q4_GPU_KV_RAM", "1", 1);
            auto b = q4::make_gpu_backend(*m, go);
            for (const char * e : {"MAYA_Q4_GPU_WINDOW_LOG", "MAYA_Q4_GPU_HEAD_HOST", "MAYA_Q4_GPU_KV_RAM"}) {
                unsetenv(e);
            }
            ahead_script(*b, t, c.n_prompt, hint, r[hint]);
            const q4::backend_counters n = b->counters();
            rep.check(hint ? n.drafts_taken > 2 && n.drafts_begun > n.drafts_taken + 2 : n.drafts_begun == 0,
                      std::to_string(n.drafts_begun) + " drafts begun ahead and " + std::to_string(n.drafts_taken) +
                          " taken" + (hint ? ": not both kinds tested" : " without the hint"));
        }
        rep.check(r[1].said.find("on the CPU") != std::string::npos, "no rows of the head on the CPU");
        rep.check(r[1].begun_there == 0 && (c.n_prompt < 200 || r[1].page_ends > 0),
                  std::to_string(r[1].page_ends) + " steps to the end of a page, " + std::to_string(r[1].begun_there) +
                      " drafts begun there");
        rep.check(r[1].begun_refused == 0 && r[1].refused > 0,
                  std::to_string(r[1].refused) + " drafts refused by the card's rows, " +
                      std::to_string(r[1].begun_refused) + " begun after them");
        window_same(r[0], r[1],
                    std::string("drafts begun ahead, the CPU has ") + c.pct + "% of the head" +
                        (c.repeatable ? ", --repeatable" : ""),
                    rep);
    }
}

// The same inputs to two sequences, of which one gives its rows and the other what it picks from them, and a draft
// after each step. lists: top lists are to be had (else only the steps that ask for them). spoiled: some rows have a
// logit that is not finite.
inline void picks_script(q4::backend & b, const std::vector<int32_t> & t, bool lists, bool spoiled,
                         const std::string & what, aside_report & rep) {
    constexpr auto all = q4::logits_mode::all, last = q4::logits_mode::last;
    struct one {
        int             n;
        q4::logits_mode mode;
        int64_t         chunk;
        int             picks;
    };
    const one     steps[] = {{9, all, 0, 0},  {1, last, 0, 0},  {1, last, 0, 20}, {2, all, 0, 0},  {2, all, 0, 1},
                             {3, all, 0, 32}, {1, last, 0, 5},  {8, all, 0, 5},   {9, all, 0, 20}, {4, all, 3, 0},
                             {4, all, 3, 20}, {4, last, 3, 20}, {4, last, 3, 0},  {2, all, 0, 20}, {4, all, 0, 0}};
    const size_t  V = b.info().n_vocab;
    const int32_t s = b.seq_new(), o = b.seq_new();
    size_t        at = 0, finite = 0, other = 0, asked = 0, had = 0;  // (rows; steps with lists)
    const auto    alike = [](const std::vector<float> & x, const std::vector<float> & y) {  // (NaN and all)
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
    };
    for (int i = 0; i < (int) (sizeof steps / sizeof *steps); ++i) {
        const one & c = steps[i];
        if (!lists && c.picks == 0) {
            continue;
        }
        std::vector<int32_t> x;
        for (int j = 0; j < c.n; ++j) {
            x.push_back(t[at++ % t.size()]);
        }
        q4::append_options ao;
        ao.logits                     = c.mode;
        ao.chunk                      = c.chunk;
        const std::vector<float> rows = window_append(b, s, x, ao, -1);
        int32_t                  next[2], drafted[2] = {-1, -1};
        float                    p[2] = {-1.0f, -1.0f};
        const auto               row  = rows.end() - (ptrdiff_t) V;
        next[0]                       = (int32_t) (std::max_element(row, rows.end()) - row);
        next[1]                       = t[at % t.size()];
        const auto draft = [&](int32_t q, int k) {  // after the likeliest token, and after another
            std::vector<int32_t> d;
            std::vector<float>   dp;
            b.draft_p(q, next[i % 5 == 3], 1, 0.0f, d, dp);
            drafted[k] = d.empty() ? -1 : d[0];
            p[k]       = dp.empty() ? -1.0f : dp[0];
        };
        draft(s, 0);
        ao.draft_next                = i % 3 != 0;
        const std::vector<float> got = window_append(b, o, x, ao, c.picks);
        draft(o, 1);
        // (of several steps, rows in place of lists; the last row alone is one step's)
        const bool               some = c.picks == 0 || (lists && (c.chunk == 0 || c.mode == last));
        const std::vector<float> want = some ? picks_of(rows, V, c.picks) : rows;
        const std::string        step = what + ", step " + std::to_string(i) + ": ";
        asked += c.picks > 0;
        had += c.picks > 0 && got.size() != rows.size();
        rep.check(alike(got, want), step + (c.picks == 0 ? "other ids" : "other lists or rows"));
        rep.check(drafted[0] == drafted[1] && std::memcmp(&p[0], &p[1], sizeof p[0]) == 0, step + "another draft");
        for (size_t r = 0; r < rows.size(); r += V) {
            const bool ok = std::all_of(rows.begin() + (ptrdiff_t) r, rows.begin() + (ptrdiff_t) (r + V),
                                        [](float v) { return std::isfinite(v); });
            (ok ? finite : other) += 1;
        }
    }
    rep.check(spoiled ? finite > 20 && other > 6 && had > 0 && had < asked : other == 0,
              what + ": " + std::to_string(finite) + " rows finite, " + std::to_string(other) + " not, lists " +
                  std::to_string(had) + " times of " + std::to_string(asked));
    std::vector<uint8_t> a, c;
    b.seq_write(s, a);
    b.seq_write(o, c);
    rep.check(a == c, what + ": another state");
}

// A copy of a model's file where the head has huge weights for the first values of its input in the rows of these
// tokens: their logits are infinite after one input in four or so
inline std::string spoiled_copy(const q4::model & m, const std::string & file, const std::vector<int32_t> & ids) {
    std::ifstream           in(file, std::ios::binary);
    std::string             bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const q4::gguf_tensor & w  = *m.w().output;
    const size_t            at = bytes.find(std::string((const char *) w.data, (size_t) w.nbytes));
    if (w.type != (uint32_t) q4::T_F32 || at == std::string::npos) {
        throw q4::error("an output head of F32 is expected");
    }
    const float huge[4] = {3e38f, 3e38f, 3e38f, 3e38f};
    for (const int32_t id : ids) {
        std::memcpy(&bytes[at + (size_t) id * (size_t) w.ne[0] * sizeof(float)], huge, sizeof huge);
    }
    std::random_device any;
    const std::string  name = "q4t-spoiled-" + std::to_string(any()) + "-" + std::to_string(any()) + ".gguf";
    const std::string  out  = (std::filesystem::temp_directory_path() / name).string();
    std::ofstream(out, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
    return out;
}

// What is picked while rows are computed. `file`: as for ahead_cases.
inline void picks_cases(const std::string & file, aside_report & rep) {
    std::unique_ptr<q4::model> m = q4::model::load(file);
    const int32_t              V = (int32_t) m->hp().n_vocab;
    const std::vector<int32_t> t = aside_tokens(97, (uint32_t) V, 79);
    q4::gpu_backend_options    go;
    go.n_ctx         = 512;
    go.n_seq_max     = 2;
    go.kv_type       = "f16";
    go.mtp           = true;
    go.verify_window = 4;
    const auto make  = [&](const q4::model & of, const char * pct, const char * top = "on",
                          const char * drafts = "auto") {
        const std::pair<const char *, const char *> env[] = {{"MAYA_Q4_GPU_WINDOW_LOG", "1"},
                                                             {"MAYA_Q4_GPU_HEAD_HOST", pct},
                                                             {"MAYA_Q4_GPU_KV_RAM", "1"},
                                                             {"MAYA_Q4_GPU_VERIFY_TOP", top},
                                                             {"MAYA_Q4_GPU_DRAFT_VOCAB", drafts}};
        for (const auto & e : env) {
            setenv(e.first, e.second, 1);
        }
        auto b = q4::make_gpu_backend(of, go);
        for (const auto & e : env) {
            unsetenv(e.first);
        }
        rep.check(b->info().description.find("on the CPU") != std::string::npos && b->info().fast_greedy_argmax,
                  "no rows of the head on the CPU, or no ids from it");
        return b;
    };
    const bool fast = m->hp().n_ff_exp[0] % 32 == 0;  // (else the fast kernels have no such rows)
    for (const char * pct : {"20", "60"}) {
        go.repeatable = !fast || std::string(pct) == "20";
        picks_script(*make(*m, pct), t, true, false, std::string("picks, the CPU has ") + pct + "% of the head", rep);
    }
    picks_script(*make(*m, "60", "off"), t, false, false, "picks without top lists", rep);
    {
        window_run lead, r;
        go.repeatable = !fast;
        ahead_script(*make(*m, "20"), t, 11, false, lead);
        auto b = make(*m, "20");
        ahead_script(*b, t, 11, true, r, &lead);
        for (size_t i = 0; i < lead.rows.size(); ++i) {
            lead.rows[i] = picks_of(lead.rows[i], (size_t) V, turn_picks(i));
        }
        window_same(lead, r, "an answer from ids and lists, drafts begun ahead", rep);
        rep.check(r.begun_refused == 0 && r.refused > 0,
                  "from picks " + std::to_string(r.refused) + " drafts refused by the card's rows, " +
                      std::to_string(r.begun_refused) + " begun after them");
        const q4::backend_counters n = b->counters();
        rep.check(n.drafts_taken > 2 && n.drafts_begun > n.drafts_taken + 2,
                  "from picks " + std::to_string(n.drafts_begun) + " drafts begun ahead and " +
                      std::to_string(n.drafts_taken) + " taken");
    }
    if (fast) {  // drafts from the first 384 rows of the head, of which the card has 256 (--repeatable: from all)
        auto          b = make(*m, "60", "on", "384");
        const int32_t s = b->seq_new();
        int           n[3] = {0, 0, 0};  // drafts among the card's rows, the CPU's, and those not to be looked at
        window_step(*b, s, {t[0], t[1], t[2]}, false);
        for (size_t i = 3; i < 15; ++i) {
            std::vector<int32_t> d;
            std::vector<float>   p;
            b->draft_p(s, t[i], 3, 0.0f, d, p);
            for (const int32_t x : d) {
                ++n[x < 256 ? 0 : x < 384 ? 1 : 2];
            }
        }
        rep.check(n[0] > 0 && n[1] > 0 && n[2] == 0,
                  std::to_string(n[0]) + " and " + std::to_string(n[1]) + " drafts of the first 384 tokens, and " +
                      std::to_string(n[2]) + " others");
    }
    for (const bool card : {true, false}) {  // among the card's rows, and among the CPU's
        const std::vector<int32_t> ids = card ? std::vector<int32_t>{2, 90} : std::vector<int32_t>{V - 200, V - 3};
        const struct copy {
            std::string path;
            ~copy() { std::remove(path.c_str()); }
        } bad{spoiled_copy(*m, file, ids)};
        std::unique_ptr<q4::model> m2 = q4::model::load(bad.path);
        picks_script(*make(*m2, "60"), t, true, true,
                     std::string("picks, infinite logits on the ") + (card ? "card" : "CPU"), rep);
    }
}

}  // namespace q4t
