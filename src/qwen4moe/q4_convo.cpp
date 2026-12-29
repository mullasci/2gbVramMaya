// Project Maya - qwen4moe
//
// The conversation state of the protocol loop: see q4_convo.h. The file layout is docs/qwen4moe/STATE.md section 4.

#include "q4_convo.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>

namespace q4 {

namespace {

std::string fmt(const char * f, ...) {
    char    b[512];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return n < 0 ? std::string() : std::string(b, (size_t) std::min<int>(n, (int) sizeof b - 1));
}

double mib(uint64_t b) {
    return (double) b / (1024.0 * 1024.0);
}

const char     FILE_MAGIC[4] = {'Q', '4', 'C', 'V'};
const uint32_t FILE_VERSION  = 1;

// --- little-endian bytes ---------------------------------------------------------------------------------------
void put_u8(std::vector<uint8_t> & o, uint8_t v) {
    o.push_back(v);
}

void put_u32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_u64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

// A reader that checks every length against the bytes left before it uses it.
struct reader {
    const uint8_t * p;
    size_t          left;

    void need(uint64_t n) const {
        if (n > (uint64_t) left) {
            throw error("cut short");
        }
    }
    uint8_t u8() {
        need(1);
        const uint8_t v = p[0];
        ++p;
        --left;
        return v;
    }
    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= (uint32_t) p[i] << (8 * i);
        }
        p += 4;
        left -= 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        p += 8;
        left -= 8;
        return v;
    }
    // n bytes in place
    const uint8_t * take(uint64_t n) {
        need(n);
        const uint8_t * at = p;
        p += n;
        left -= (size_t) n;
        return at;
    }
};

}  // namespace

uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc) {
    static uint32_t t[8][256];  // t[k][b]: byte b with k zero bytes behind it
    static bool     made = [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            t[0][i] = c;
        }
        for (int k = 1; k < 8; ++k) {
            for (uint32_t i = 0; i < 256; ++i) {
                t[k][i] = t[0][t[k - 1][i] & 0xFFu] ^ (t[k - 1][i] >> 8);
            }
        }
        return true;
    }();
    (void) made;
    crc = ~crc;
    for (; n >= 8; n -= 8, data += 8) {
        const uint32_t a = crc ^ ((uint32_t) data[0] | (uint32_t) data[1] << 8 | (uint32_t) data[2] << 16 |
                                  (uint32_t) data[3] << 24);
        crc = t[7][a & 0xFFu] ^ t[6][(a >> 8) & 0xFFu] ^ t[5][(a >> 16) & 0xFFu] ^ t[4][a >> 24] ^ t[3][data[4]] ^
              t[2][data[5]] ^ t[1][data[6]] ^ t[0][data[7]];
    }
    for (; n > 0; --n, ++data) {
        crc = t[0][(crc ^ *data) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

struct convo::impl {
    struct point {
        int32_t  id    = -1;
        int64_t  pos   = 0;
        uint64_t bytes = 0;
        bool     root  = false;
        bool     prot  = false;  // the current prompt's len - 1 or last-turn point: given up just before the root
    };
    struct kept_point {
        int64_t              pos  = 0;
        bool                 root = false;
        std::vector<uint8_t> bytes;
    };
    // A conversation set aside: its state and its points as bytes, or, where the backend can hold it (seq_park), its
    // number there and its points as they were
    struct kept_conv {
        std::vector<int32_t>    hist;
        std::vector<uint8_t>    state;
        std::vector<kept_point> pts;
        int32_t                 park = -1;
        std::vector<point>      points;    // (park >= 0)
        uint64_t                held = 0;  // (park >= 0) what the state and the points hold in the backend
        uint64_t                used   = 0;
        uint64_t                worth  = 0;  // kept_limit: the lowest is given up
        bool                    pinned = false;

        uint64_t bytes() const {
            uint64_t b = held + state.size() + hist.size() * sizeof(int32_t);
            for (const kept_point & k : pts) {
                b += k.bytes.size();
            }
            return b;
        }
        size_t n_points() const { return park >= 0 ? points.size() : pts.size(); }
    };

    backend &     be;
    convo_options o;
    log_fn        log;
    bool          io       = false;
    uint64_t      fallback = 1;  // a point's size when the backend does not say

    int32_t              seq = -1;
    std::vector<int32_t> live;
    std::vector<point>   pts;
    uint64_t             pts_bytes = 0;
    uint64_t             tick      = 0;
    bool                 pinned    = false;
    int64_t              written_n = 0;
    int64_t              asked     = 0;   // the length of the prompt being answered
    std::vector<int64_t> plan_roots;  // the root points planned for the read in flight
    std::vector<int64_t> plan_prot;   // its len - 1 and last-turn points

    std::vector<kept_conv> kept;
    uint64_t               kept_b = 0;
    uint64_t               given_up = 0;  // the highest worth of those given up so far
    // the steering setting the live and kept conversations were read with (set_steer); 0 = none
    uint32_t steer_key  = 0;
    bool     steer_seen = false;

    impl(backend & b, const convo_options & opt, log_fn l) : be(b), o(opt), log(std::move(l)) {
        io       = be.state_io();
        fallback = std::max<uint64_t>(1, be.memory().state_per_seq);
    }

    void say(const std::string & s) {
        if (log) {
            log(s);
        }
    }

    int32_t get_seq() {
        if (seq < 0) {
            seq = be.seq_new();
            live.clear();
        }
        return seq;
    }

    // --- restore points ----------------------------------------------------------------------------------------
    bool points_on() const { return o.points_max > 0 && o.points_bytes > 0; }

    uint64_t cost_at(int64_t pos) const {
        const uint64_t b = be.rp_bytes_at(pos);
        return b > 0 ? b : fallback;
    }

    void free_point(size_t i) {
        const int32_t id = pts[i].id;
        pts_bytes -= std::min(pts_bytes, pts[i].bytes);
        pts.erase(pts.begin() + (ptrdiff_t) i);
        be.rp_free(id);
    }

    void free_above(int64_t p) {
        for (size_t i = 0; i < pts.size();) {
            if (pts[i].pos > p) {
                free_point(i);
            } else {
                ++i;
            }
        }
    }

    void free_all_points() {
        try {
            free_above(-1);
        } catch (...) {
            pts.clear();
            pts_bytes = 0;
        }
    }

    // What losing a point costs: a prompt that parts behind it reads again what lies between it and the point before.
    // That counts the less, the further the point is from the end, as most prompts part near it. So the points left lie
    // close together near the end and ever further apart towards the beginning. The end is that of the prompt room is
    // made for, not the live sequence's: next to that lie the last prompt's points, which would outweigh all others.
    double loss(const point & p) const {
        int64_t before = 0;
        for (const point & q : pts) {
            before = q.pos < p.pos ? std::max(before, q.pos) : before;
        }
        const int64_t end = std::max(asked, (int64_t) live.size());
        return (double) (p.pos - before) / (double) (end - p.pos + 1);
    }

    // gives up the point that costs least to lose: the current prompt's len - 1 and last-turn points only when no other
    // is left, a root one after them; passes < 3 stops earlier (1: neither, 2: no root); false: none left
    bool evict_one(size_t keep = SIZE_MAX, int passes = 3) {
        size_t low = SIZE_MAX;
        for (int pass = 0; pass < passes && low == SIZE_MAX; ++pass) {
            for (size_t i = 0; i < pts.size(); ++i) {
                if (i == keep || (pass < 2 && pts[i].root) || (pass == 0 && pts[i].prot)) {
                    continue;
                }
                if (low == SIZE_MAX || loss(pts[i]) < loss(pts[low])) {
                    low = i;
                }
            }
        }
        if (low == SIZE_MAX) {
            return false;
        }
        free_point(low);
        return true;
    }

    bool over(size_t n_more, uint64_t b_more) const {
        return pts.size() + n_more > (size_t) std::max(0, o.points_max) || b_more > o.points_bytes ||
               pts_bytes > o.points_bytes - b_more;
    }

    // Room for n_more points holding b_more bytes, by giving up points; false when even none left is not enough.
    bool make_room(size_t n_more, uint64_t b_more, int passes = 3) {
        while (over(n_more, b_more)) {
            if (!evict_one(SIZE_MAX, passes)) {
                return false;
            }
        }
        return true;
    }

    // Keeps a point the backend took (room was made for it); a backend that says more than it planned is held to the
    // budget at once, the new point given up last.
    void add_point(const restore_point & rp, bool root, bool prot = false, int passes = 3) {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == rp.pos) {  // (a newer copy of the same state)
                free_point(i);
                break;
            }
        }
        const uint64_t bytes = rp.bytes > 0 ? rp.bytes : fallback;
        if (!points_on() || bytes > o.points_bytes) {
            be.rp_free(rp.id);
            return;
        }
        pts.push_back(point{rp.id, rp.pos, bytes, root, prot});
        pts_bytes += bytes;
        while (over(0, 0) && evict_one(pts.size() - 1, passes)) {
        }
        if (over(0, 0)) {
            free_point(pts.size() - 1);
        }
    }

    // takes a point at the live sequence's length, room made first (by the points evict_one's passes may give up)
    void take_here(bool root, bool prot = false, int passes = 3) {
        const int64_t  len  = (int64_t) live.size();
        const uint64_t cost = cost_at(len);
        if (!points_on() || len <= 0 || cost > o.points_bytes) {
            return;
        }
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == len) {  // the same state: freed before its replacement is taken
                free_point(i);
                break;
            }
        }
        if (!make_room(1, cost, passes)) {
            return;
        }
        add_point(be.rp_take(get_seq()), root, prot, passes);
    }

    // --- where a prompt can go on from -------------------------------------------------------------------------
    // how many inputs two histories have in common from the first on
    static int64_t alike(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
        const size_t m = std::min(a.size(), b.size());
        return (int64_t) (std::mismatch(a.begin(), a.begin() + (ptrdiff_t) m, b.begin()).first - a.begin());
    }

    // the longest usable prefix of ids (shorter than ids) that a history and its points reach; *at_point: the
    // position of the point used (-1: the history goes on as it is)
    static int64_t reach(const std::vector<int32_t> & hist, const std::vector<int64_t> & positions,
                         const std::vector<int32_t> & ids, int64_t * at_point) {
        const int64_t n   = (int64_t) ids.size();
        const int64_t lcp = alike(hist, ids);
        *at_point = -1;
        if (lcp == (int64_t) hist.size() && lcp < n) {
            return lcp;
        }
        int64_t best = -1;
        for (int64_t p : positions) {
            if (p <= lcp && p < n && p > best) {
                best = p;
            }
        }
        if (best >= 0) {
            *at_point = best;
            return best;
        }
        return 0;
    }

    std::vector<int64_t> live_positions() const {
        std::vector<int64_t> v;
        for (const point & p : pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    static std::vector<int64_t> kept_positions(const kept_conv & c) {
        std::vector<int64_t> v;
        for (const kept_point & p : c.pts) {
            v.push_back(p.pos);
        }
        for (const point & p : c.points) {
            v.push_back(p.pos);
        }
        return v;
    }

    // --- conversations set aside -------------------------------------------------------------------------------
    // what the backend holds of a conversation that is given up
    void let_go(kept_conv & c) {
        if (c.park >= 0) {
            be.park_free(c.park);
            c.park = -1;
        }
        for (const point & p : c.points) {
            be.rp_free(p.id);
        }
        c.points.clear();
        c.held = 0;
    }

    void kept_erase(size_t i) {
        kept_b -= std::min(kept_b, kept[i].bytes());
        let_go(kept[i]);
        kept.erase(kept.begin() + (ptrdiff_t) i);
    }

    // The conversation out of the list, for the caller
    kept_conv kept_take(size_t i) {
        kept_conv c = std::move(kept[i]);
        kept_b -= std::min(kept_b, c.bytes());
        kept.erase(kept.begin() + (ptrdiff_t) i);
        return c;
    }

    // the limits: keep_max unpinned ones (and one pinned beyond), keep_bytes (one is kept even when it alone is
    // over); given up is the one of the lowest worth, the pinned ones last, never `newest`. A conversation's worth when
    // it is set aside is its length, which is what it costs to read it again, on top of what was given up last. So
    // short ones go before a long one, the one used longest ago first among equals, and a long one goes in the end when
    // enough others came after it: an agent's parent outlives its workers, however many come one after the other.
    // (extra: more allowed, as when the file is read: save() writes the live conversation and a pinned one too)
    void kept_limit(size_t newest, size_t extra = 0) {
        const size_t cap = (size_t) std::max(0, o.keep_max) + extra;
        for (;;) {
            size_t unpinned = 0;
            for (const kept_conv & c : kept) {
                unpinned += c.pinned ? 0 : 1;
            }
            const bool too_many = unpinned > cap || kept.size() > cap + 1;
            const bool too_big  = kept_b > o.keep_bytes && kept.size() > 1;
            if (!too_many && !too_big) {
                return;
            }
            size_t     low  = SIZE_MAX;
            const auto less = [&](size_t a, size_t b) {
                return kept[a].worth != kept[b].worth ? kept[a].worth < kept[b].worth : kept[a].used < kept[b].used;
            };
            for (int pass = 0; pass < 2 && low == SIZE_MAX; ++pass) {
                for (size_t i = 0; i < kept.size(); ++i) {
                    if (i == newest || (pass == 0 && kept[i].pinned)) {
                        continue;
                    }
                    if (low == SIZE_MAX || less(i, low)) {
                        low = i;
                    }
                }
            }
            if (low == SIZE_MAX) {
                if (newest < kept.size() && kept.size() == 1 && too_many) {
                    kept_erase(newest);  // (keep_max 0 and not pinned)
                }
                return;
            }
            say(fmt("maya-qwen4moe: slots: gave up a kept conversation of %zu tokens (%.1f MiB; the shortest, or used "
                    "longest ago)", kept[low].hist.size(), mib(kept[low].bytes())));
            given_up = std::max(given_up, kept[low].worth);
            kept_erase(low);
            if (newest != SIZE_MAX && low < newest) {
                --newest;
            }
        }
    }

    // Sets the live conversation aside. move: the live sequence is emptied, and the conversation stays in the backend
    // where that can hold it (seq_park), else its bytes are kept and its points freed. Not move: its bytes are kept and
    // the live one goes on as it is.
    void set_aside(bool move) {
        if (live.empty() || seq < 0 || steer_key != 0) {  // (a steered conversation is not set aside)
            return;
        }
        kept_conv c;
        try {
            c.park = move ? be.seq_park(seq) : -1;
            if (c.park >= 0) {
                c.held = be.park_bytes(c.park) + pts_bytes;
                c.hist.swap(live);
                c.points.swap(pts);
                pts_bytes = 0;
            } else {
                c.hist = live;
                write_live(c, pts);
            }
        } catch (const std::exception & e) {
            say(std::string("maya-qwen4moe: slots: could not set a conversation aside: ") + e.what());
            if (move) {
                drop();
            }
            return;
        }
        c.used   = ++tick;
        c.worth  = given_up + (uint64_t) c.hist.size();
        c.pinned = pinned;
        say(fmt("maya-qwen4moe: slots: set aside a conversation of %zu tokens (%.1f MiB, %zu restore points%s%s)",
                c.hist.size(), mib(c.bytes()), c.n_points(), c.park >= 0 ? ", in place" : "",
                c.pinned ? ", kept for its next turn" : ""));
        const bool in_place = c.park >= 0;
        kept_b += c.bytes();
        kept.push_back(std::move(c));
        kept_limit(kept.size() - 1);
        if (move) {
            if (!in_place) {
                free_all_points();
                be.seq_clear(seq);
            }
            live.clear();
            pinned = false;
        }
    }

    // The live sequence becomes c, which is out of the list. c's bytes stay as they are; what the backend held of it is
    // the live sequence's then. Throws after cleaning up: the live sequence is then empty.
    void take_back(kept_conv & c) {
        free_all_points();
        try {
            if (c.park >= 0) {
                be.seq_unpark(get_seq(), c.park);
                c.park = -1;
            } else {
                be.seq_read(get_seq(), c.state.data(), c.state.size());
            }
            if (be.seq_len(seq) != (int64_t) c.hist.size()) {
                throw error(fmt("it holds %lld inputs, its history %zu", (long long) be.seq_len(seq), c.hist.size()));
            }
            live = c.hist;
            pts.swap(c.points);
            c.held = 0;
            for (const point & p : pts) {
                pts_bytes += p.bytes;
            }
            for (const kept_point & k : c.pts) {
                const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                if (rp.pos > (int64_t) live.size()) {
                    be.rp_free(rp.id);
                    throw error("a restore point past its conversation");
                }
                add_point(rp, k.root);
            }
        } catch (...) {
            free_all_points();
            let_go(c);
            live.clear();
            try {
                be.seq_clear(seq);
            } catch (...) {
            }
            throw;
        }
        pinned = false;
        say(fmt("maya-qwen4moe: slots: took back a conversation of %zu tokens (%zu restore points)", live.size(),
                pts.size()));
    }

    // --- the prompt path ---------------------------------------------------------------------------------------
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & mk, std::vector<int64_t> & snap_at,
                    bool cold) {
        snap_at.clear();
        plan_roots.clear();
        plan_prot.clear();
        written_n = 0;
        get_seq();
        for (point & p : pts) {
            p.prot = false;  // (the last prompt's; plan() marks this one's)
        }
        const int64_t n = (int64_t) ids.size();
        asked           = n;

        int64_t at_live = -1;
        int64_t r_live  = cold ? 0 : reach(live, live_positions(), ids, &at_live);

        // where ids part from the conversation they are most alike to (plan)
        int64_t part = alike(live, ids);
        for (const kept_conv & c : kept) {
            part = std::max(part, alike(c.hist, ids));
        }

        // a kept conversation that goes further (never for a cold request: every prompt is read from token 0)
        size_t  best   = SIZE_MAX;
        int64_t r_best = r_live;
        if (io && !cold) {
            for (size_t i = 0; i < kept.size(); ++i) {
                int64_t       at = -1;
                const int64_t r  = reach(kept[i].hist, kept_positions(kept[i]), ids, &at);
                if (r > r_best || (r == r_best && best != SIZE_MAX && r > 0 && kept[i].used > kept[best].used)) {
                    best   = i;
                    r_best = r;
                }
            }
        }
        const bool keep_on = io && (o.keep_max > 0 || pinned);
        if (best != SIZE_MAX) {
            kept_conv c = kept_take(best);
            // A prompt that shares only the beginning with it (the system prompt) is another conversation's: this one
            // stays set aside for its own next turn, and the prompt goes on from a copy
            int64_t root_at = 0;
            for (const kept_point & p : c.pts) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            for (const point & p : c.points) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            c.pinned         = c.pinned && r_best <= root_at;  // (its own follow-up goes on past the root)
            const bool stays = c.pinned || (o.keep_max > 0 && (int64_t) c.hist.size() - r_best >= o.keep_min);
            if (keep_on && ((int64_t) live.size() >= o.keep_min || pinned)) {
                set_aside(true);
            } else {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                pinned = false;
            }
            try {
                const bool in_place = c.park >= 0;
                take_back(c);
                if (stays && in_place) {
                    pinned = c.pinned;
                    set_aside(false);
                    pinned = false;
                } else if (stays) {
                    kept_b += c.bytes();
                    kept.push_back(std::move(c));
                }
            } catch (const std::exception & e) {
                say(std::string("maya-qwen4moe: slots: a kept conversation was refused (read from 0): ") + e.what());
            }
            r_live = reach(live, live_positions(), ids, &at_live);
            kept_limit(SIZE_MAX);  // (the file's reading may have kept more)
        } else {
            int64_t root_at = 0;
            for (const point & p : pts) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            if (pinned && r_live > root_at) {
                pinned = false;  // PAUSE keep's follow-up: it goes on past the root (a prompt that only shares the
                                 // root is another conversation, and the pinned one is set aside below)
            }
            if (keep_on && r_live < (int64_t) live.size() &&
                (pinned || ((int64_t) live.size() - r_live >= o.keep_min && o.keep_max > 0))) {
                set_aside(r_live == 0);  // a copy, unless nothing of it is reused
                pinned = false;          // (the copy holds the pin)
                r_live = reach(live, live_positions(), ids, &at_live);
            }
        }

        // bring the live sequence there
        if (at_live >= 0) {
            for (const point & p : pts) {
                if (p.pos == at_live) {
                    be.seq_restore(seq, p.id);
                    break;
                }
            }
            live.resize((size_t) at_live);
            free_above(at_live);
        } else if (r_live == 0 && !live.empty()) {
            be.seq_clear(seq);
            live.clear();
            free_all_points();
        } else if (live.empty()) {
            free_all_points();
        }
        const int64_t reused = (int64_t) live.size();

        // len - 1, when the live state ends right there
        bool have = false;
        for (const point & p : pts) {
            have = have || p.pos == reused;
        }
        if (reused > 0 && reused == n - 1 && !have) {
            take_here(false, true);
        }
        plan(ids, mk, reused, part, snap_at);
        return reused;
    }

    void plan(const std::vector<int32_t> & ids, const convo_marks & mk, int64_t from, int64_t part,
              std::vector<int64_t> & at) {
        at.clear();
        if (!points_on()) {
            return;
        }
        const int64_t                         n = (int64_t) ids.size();
        std::vector<std::pair<int64_t, bool>> cand;
        auto want = [&](int64_t p, bool root) {
            if (p <= from || p > n - 1 || p <= 0) {
                return;
            }
            for (auto & c : cand) {
                if (c.first == p) {
                    c.second = c.second || root;
                    return;
                }
            }
            cand.emplace_back(p, root);
        };
        want(n - 1, false);
        int64_t second = -1, last = -1, seen = 0;
        if (o.turn_id >= 0) {
            for (int64_t i = 0; i < n; ++i) {
                if (ids[(size_t) i] == o.turn_id) {
                    if (++seen == 2) {
                        second = i;
                    }
                    last = i;
                }
            }
        }
        want(mk.shared > 0 ? mk.shared : second, true);
        if (part < n && part - from >= o.part_least) {
            want(part - o.part_before, true);
        }
        want(last, false);
        for (point & p : pts) {  // the points the next turn goes on from: given up after the others (written ones too)
            p.prot = p.prot || p.pos == n - 1 || (last > 0 && p.pos == last);
        }
        for (int32_t m : mk.marks) {
            want(m, false);
        }
        if (mk.tail > 0) {
            want(mk.tail, false);  // (the server's tail=<pos>: a position of this prompt, as marks and shared are)
        }
        if (o.every > 0 && n >= 2) {  // the last one first, each twice as far from the next one as that from the one after
            int64_t p = ((n - 2) / o.every) * o.every;
            for (int64_t step = o.every; p > from; p -= step, step *= 2) {
                want(p, false);
            }
        }
        // within the budget, in that order of priority
        uint64_t total = 0;
        for (const auto & c : cand) {
            if ((int64_t) at.size() >= o.points_max) {
                break;
            }
            const uint64_t b = cost_at(c.first);
            if (b > o.points_bytes || total > o.points_bytes - b) {
                continue;
            }
            total += b;
            at.push_back(c.first);
            if (c.second) {
                plan_roots.push_back(c.first);
            }
            if (c.first == n - 1 || c.first == last) {
                plan_prot.push_back(c.first);
            }
        }
        std::sort(at.begin(), at.end());
        if (!at.empty() && !make_room(at.size(), total)) {
            at.clear();  // (cannot happen: the plan fits an empty budget)
            plan_roots.clear();
            plan_prot.clear();
        }
    }

    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps) {
        live.insert(live.end(), ids.begin() + (ptrdiff_t) from, ids.begin() + (ptrdiff_t) (from + n_done));
        for (size_t i = 0; i < rps.size(); ++i) {
            const bool root = std::find(plan_roots.begin(), plan_roots.end(), rps[i].pos) != plan_roots.end();
            const bool prot = std::find(plan_prot.begin(), plan_prot.end(), rps[i].pos) != plan_prot.end();
            try {
                add_point(rps[i], root, prot);
            } catch (...) {
                for (size_t k = i + 1; k < rps.size(); ++k) {
                    be.rp_free(rps[k].id);
                }
                throw;
            }
        }
        plan_roots.clear();
        plan_prot.clear();
    }

    void written(int32_t tok) {
        live.push_back(tok);
        ++written_n;
        if (o.written_every > 0 && written_n % o.written_every == 0) {
            take_here(false, false, 1);  // gives up only points that are neither root nor the prompt's len - 1 or
                                         // last turn: a long answer keeps where the next turn goes on from
        }
    }

    void drop() {
        live.clear();
        pinned = false;
        free_all_points();
        if (seq >= 0) {
            try {
                be.seq_clear(seq);
            } catch (...) {
                try {
                    be.seq_free(seq);
                } catch (...) {
                }
                seq = -1;  // a new one on the next request
            }
        }
    }

    // --- the file ----------------------------------------------------------------------------------------------
    std::filesystem::path path() const { return std::filesystem::u8path(o.file); }

    // A conversation's record: its body's length and CRC-32, then the body, whose large parts (gigabytes in a long
    // chat) go to the file from where they are. Returns the record's bytes; 0: over `room`, nothing written.
    static uint64_t put_conv(std::ostream & f, const kept_conv & c, uint64_t room) {
        std::vector<uint8_t> first, count;
        put_u64(first, c.used);
        put_u8(first, c.pinned ? 1 : 0);
        put_u64(first, (uint64_t) c.hist.size());
        for (int32_t t : c.hist) {
            put_u32(first, (uint32_t) t);
        }
        put_u64(first, (uint64_t) c.state.size());
        put_u32(count, (uint32_t) c.pts.size());
        std::vector<std::vector<uint8_t>> heads(c.pts.size());  // each point's position, kind and length
        std::vector<const std::vector<uint8_t> *> parts = {&first, &c.state, &count};
        for (size_t i = 0; i < c.pts.size(); ++i) {
            put_u64(heads[i], (uint64_t) c.pts[i].pos);
            put_u8(heads[i], c.pts[i].root ? 1 : 0);
            put_u64(heads[i], (uint64_t) c.pts[i].bytes.size());
            parts.push_back(&heads[i]);
            parts.push_back(&c.pts[i].bytes);
        }
        uint64_t n   = 0;
        uint32_t crc = 0;
        for (const auto * p : parts) {
            n += p->size();
        }
        if (n + 12 > room) {
            return 0;
        }
        for (const auto * p : parts) {
            crc = crc32_of(p->data(), p->size(), crc);
        }
        std::vector<uint8_t> lead;
        put_u64(lead, n);
        put_u32(lead, crc);
        f.write((const char *) lead.data(), (std::streamsize) lead.size());
        for (const auto * p : parts) {
            f.write((const char *) p->data(), (std::streamsize) p->size());
        }
        return n + 12;
    }

    // What the live sequence holds, and points of it, as c's bytes
    void write_live(kept_conv & c, const std::vector<point> & points) {
        be.seq_write(seq, c.state);
        for (const point & p : points) {
            kept_point k;
            k.pos  = p.pos;
            k.root = p.root;
            be.rp_write(p.id, k.bytes);
            c.pts.push_back(std::move(k));
        }
    }

    void save() {
        if (o.file.empty() || !io) {
            return;
        }
        if (steer_key != 0) {  // (a steered conversation is not written: its setting is not recorded in the file)
            say("maya-qwen4moe: slots: the conversation is steered: nothing is written to the file");
            return;
        }
        std::vector<size_t> order;
        for (size_t i = 0; i < kept.size(); ++i) {
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return kept[a].used > kept[b].used; });

        const auto header = [&](size_t records) {
            std::vector<uint8_t> h(FILE_MAGIC, FILE_MAGIC + 4);
            put_u32(h, FILE_VERSION);
            put_u32(h, (uint32_t) o.key.size());
            h.insert(h.end(), o.key.begin(), o.key.end());
            put_u32(h, (uint32_t) records);
            put_u32(h, crc32_of(h.data(), h.size()));
            return h;
        };
        const std::filesystem::path p   = path();
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::error_code ec;
        size_t          n_rec = 0, n_tok = 0;
        uint64_t        total = header(0).size();
        {
            // one conversation after another, each one's bytes given up once they are written; the header again at the
            // end, when the number of records is known
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write((const char *) header(0).data(), (std::streamsize) total);
            const auto add = [&](const kept_conv & c, uint64_t tokens) {
                const uint64_t n = put_conv(f, c, o.file_bytes - std::min(o.file_bytes, total));
                if (n == 0) {
                    say(fmt("maya-qwen4moe: slots: a conversation of %zu tokens (%.1f MiB) is not written: the file "
                            "would be over its %.0f MiB", (size_t) tokens, mib(c.bytes()), mib(o.file_bytes)));
                    return;
                }
                total += n;
                n_tok += (size_t) tokens;
                ++n_rec;
            };
            int32_t aside = -1;  // the live conversation, while those that the backend holds are written
            if (!live.empty() && seq >= 0) {
                try {
                    kept_conv c;
                    c.hist = live;
                    write_live(c, pts);
                    c.used   = ++tick;
                    c.pinned = pinned;  // (PAUSE keep's pin, as the record says; a reader ignores it)
                    add(c, live.size());
                } catch (const std::exception & e) {
                    say(std::string("maya-qwen4moe: slots: the live conversation could not be written: ") + e.what());
                }
                if (std::any_of(kept.begin(), kept.end(), [](const kept_conv & c) { return c.park >= 0; })) {
                    aside = be.seq_park(seq);
                }
            }
            for (size_t i : order) {
                kept_conv & k = kept[i];
                if (k.park < 0) {
                    add(k, k.hist.size());
                    continue;
                }
                kept_conv c;
                c.hist   = k.hist;
                c.used   = k.used;
                c.pinned = k.pinned;
                be.seq_unpark(get_seq(), k.park);
                k.park = -1;
                write_live(c, k.points);
                k.park = be.seq_park(seq);
                add(c, c.hist.size());
            }
            if (aside >= 0) {
                be.seq_unpark(seq, aside);
            }
            f.seekp(0);
            f.write((const char *) header(n_rec).data(), (std::streamsize) header(n_rec).size());
            f.flush();
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                say("maya-qwen4moe: slots: could not write " + o.file + " (kept conversations not saved)");
                return;
            }
        }
        std::filesystem::rename(tmp, p, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(tmp, ec2);
            say("maya-qwen4moe: slots: could not rename the kept conversations' file to " + o.file + ": " +
                ec.message());
            return;
        }
        say(fmt("maya-qwen4moe: slots: wrote %zu conversation%s (%zu tokens, %.1f MiB) to ", n_rec,
                n_rec == 1 ? "" : "s", n_tok, mib(total)) +
            o.file);
    }

    void load() {
        if (o.file.empty() || !io) {
            return;
        }
        const std::filesystem::path p = path();
        std::error_code             ec;
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);  // a save cut short (the engine was killed while writing)
        if (!std::filesystem::exists(p, ec)) {
            return;
        }
        const uintmax_t size = std::filesystem::file_size(p, ec);
        if (ec || size > o.file_bytes || size > (uintmax_t) SIZE_MAX / 2) {
            say("maya-qwen4moe: slots: " + o.file + " is not read (its size is unknown or over the cap)");
            return;
        }
        std::vector<uint8_t> buf((size_t) size);
        {
            std::ifstream f(p, std::ios::binary);
            f.read((char *) buf.data(), (std::streamsize) buf.size());
            if (!f) {
                say("maya-qwen4moe: slots: could not read " + o.file);
                return;
            }
        }
        reader   r{buf.data(), buf.size()};
        uint32_t n_rec = 0;
        try {
            const uint8_t * magic = r.take(4);
            if (std::memcmp(magic, FILE_MAGIC, 4) != 0) {
                throw error("not a kept conversations' file");
            }
            if (r.u32() != FILE_VERSION) {
                throw error("another version of the layout");
            }
            const uint32_t kl  = r.u32();
            const uint8_t * kp = r.take(kl);
            n_rec              = r.u32();
            const size_t   hn  = (size_t) (r.p - buf.data());
            if (r.u32() != crc32_of(buf.data(), hn)) {
                throw error("its header is damaged");
            }
            if (std::string((const char *) kp, kl) != o.key) {
                throw error("another model's, engine's or settings'");
            }
        } catch (const std::exception & e) {
            say("maya-qwen4moe: slots: " + o.file + " is not read: " + e.what());
            return;
        }
        size_t taken = 0, refused = 0;
        for (uint32_t i = 0; i < n_rec && r.left > 0; ++i) {
            kept_conv       c;
            uint64_t        len = 0;
            uint32_t        crc = 0;
            const uint8_t * b   = nullptr;
            try {
                len = r.u64();
                crc = r.u32();
                b   = r.take(len);
            } catch (const std::exception &) {
                ++refused;
                say(fmt("maya-qwen4moe: slots: ") + o.file + " is cut short: its other conversations are not read");
                break;
            }
            try {
                if (crc32_of(b, (size_t) len) != crc) {
                    throw error("damaged (CRC-32)");
                }
                reader q{b, (size_t) len};
                q.u64();
                q.u8();
                const uint64_t nh = q.u64();
                if (nh == 0 || nh > (uint64_t) q.left / 4) {
                    throw error("a history of a wrong length");
                }
                c.hist.resize((size_t) nh);
                for (auto & t : c.hist) {
                    t = (int32_t) q.u32();
                }
                const uint64_t sl = q.u64();
                const uint8_t * s = q.take(sl);
                c.state.assign(s, s + sl);
                const uint32_t np = q.u32();
                if (np > (uint32_t) std::max(0, o.points_max) + 64u) {
                    throw error("too many restore points");
                }
                for (uint32_t k = 0; k < np; ++k) {
                    kept_point kp;
                    kp.pos = (int64_t) q.u64();
                    kp.root = q.u8() != 0;
                    const uint64_t bl = q.u64();
                    const uint8_t * bb = q.take(bl);
                    kp.bytes.assign(bb, bb + bl);
                    if (kp.pos <= 0 || kp.pos > (int64_t) nh) {
                        throw error("a restore point past its conversation");
                    }
                    c.pts.push_back(std::move(kp));
                }
                if (q.left != 0) {
                    throw error("bytes past its end");
                }
                // what the backend says of the bytes (it checks the model, the geometry and every length)
                be.seq_read(get_seq(), c.state.data(), c.state.size());
                const int64_t got = be.seq_len(seq);
                be.seq_clear(seq);
                if (got != (int64_t) nh) {
                    throw error("its state and its history differ in length");
                }
                for (const kept_point & k : c.pts) {
                    const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                    be.rp_free(rp.id);
                    if (rp.pos != k.pos) {
                        throw error("a restore point at another position");
                    }
                }
            } catch (const std::exception & e) {
                ++refused;
                say(fmt("maya-qwen4moe: slots: conversation %u of ", i + 1) + o.file + " is not read: " + e.what());
                continue;
            }
            c.used   = (uint64_t) (n_rec - i);
            c.worth  = (uint64_t) c.hist.size();
            c.pinned = false;
            kept_b += c.bytes();
            kept.push_back(std::move(c));
            ++taken;
        }
        tick = std::max<uint64_t>(tick, n_rec);
        kept_limit(SIZE_MAX, 2);  // all save() wrote: the live conversation, keep_max kept ones and a pinned one
        live.clear();
        say(fmt("maya-qwen4moe: slots: read %zu conversation%s from ", taken, taken == 1 ? "" : "s") + o.file +
            (refused ? fmt(" (%zu refused)", refused) : std::string()));
    }
};

convo::convo(backend & be, const convo_options & o, log_fn log) : p_(new impl(be, o, std::move(log))) {}

convo::~convo() {
    try {
        for (auto & c : p_->kept) {
            p_->let_go(c);
        }
        p_->free_all_points();
        if (p_->seq >= 0) {
            p_->be.seq_free(p_->seq);
        }
    } catch (...) {
    }
}

const std::vector<int32_t> & convo::live() const {
    return p_->live;
}

int32_t convo::seq() {
    return p_->get_seq();
}

int64_t convo::prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                       bool cold) {
    return p_->prepare(ids, m, snap_at, cold);
}

void convo::read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done,
                 const std::vector<restore_point> & rps) {
    p_->read(ids, from, n_done, rps);
}

void convo::written(int32_t tok) {
    p_->written(tok);
}

void convo::set_steer(uint32_t key) {
    impl & P = *p_;
    if (!P.steer_seen) {
        P.steer_seen = true;
        P.steer_key  = key;
        if (key != 0 && !P.kept.empty()) {  // (the file keeps no record of a conversation's setting)
            while (!P.kept.empty()) {
                P.kept_erase(P.kept.size() - 1);
            }
            P.say("maya-qwen4moe: slots: a steered request: the conversations read from the file are given up");
        }
        return;
    }
    if (key == P.steer_key) {
        return;
    }
    const size_t n = P.kept.size();
    P.steer_key    = key;
    P.drop();
    while (!P.kept.empty()) {
        P.kept_erase(P.kept.size() - 1);
    }
    if (n > 0) {
        P.say("maya-qwen4moe: slots: the steering setting changed: gave up " + std::to_string(n) +
              " kept conversation(s) and the live one");
    }
}

void convo::keep() {
    p_->pinned = !p_->live.empty();
}

void convo::drop() {
    p_->drop();
}

void convo::load() {
    try {
        p_->load();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-qwen4moe: slots: the file was not read: ") + e.what());
    }
}

void convo::save() {
    try {
        p_->save();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-qwen4moe: slots: the file was not written: ") + e.what());
    }
}

size_t convo::kept() const {
    return p_->kept.size();
}

uint64_t convo::kept_bytes() const {
    return p_->kept_b;
}

std::vector<int64_t> convo::point_positions() const {
    std::vector<int64_t> v = p_->live_positions();
    std::sort(v.begin(), v.end());
    return v;
}

uint64_t convo::point_bytes() const {
    return p_->pts_bytes;
}

}  // namespace q4
