// Project Maya - qwen4moe
//
// q4_dev_moe_share.cpp - the host's side of routed experts shared with the card (q4_dev_moe_share.h).

#include "q4_dev_moe_share.h"

#include "q4_dev_lane_fitq.h"  // q4_lane_pool
#include "q4_gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#endif

namespace {

constexpr size_t k_line = 64;  // a flag has a cache line of its own: the side that polls it is not disturbed

// the flags: 32-bit words in pinned memory with one writer each, the card or the host
uint32_t flag_load(const uint8_t * p) {
#if defined(_MSC_VER) && !defined(__clang__)
    const uint32_t v = *reinterpret_cast<const volatile uint32_t *>(p);
    _ReadWriteBarrier();  // (x64 loads are in order)
    return v;
#else
    return __atomic_load_n(reinterpret_cast<const uint32_t *>(p), __ATOMIC_ACQUIRE);
#endif
}
void flag_store(uint8_t * p, uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    _ReadWriteBarrier();  // (x64 stores are in order)
    *reinterpret_cast<volatile uint32_t *>(p) = v;
#else
    __atomic_store_n(reinterpret_cast<uint32_t *>(p), v, __ATOMIC_RELEASE);
#endif
}

void relax() {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    _mm_pause();
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

}  // namespace

struct q4_moe_share::impl {
    std::thread             thread;
    std::mutex              mu;
    std::condition_variable cv;
    uint64_t                step = 0;       // under mu: steps begun ...
    bool                    idle = true;    // under mu: ... and the last one is served
    bool                    stop = false;   // under mu
    int32_t                 T[2] = {0, 0};  // under mu: the inputs of that step, or of two at once ...
    int32_t                 m[2] = {0, 0};  // ... and the host's slots of each input
    std::exception_ptr      err;            // under mu
    std::atomic<bool>       cancel{false};  // leave the step
};

q4_moe_share::q4_moe_share(q4_dev_ops & ops, const q4_launch & l, const sizes & z, std::vector<layer> layers) :
    ops_(ops), l_(l), z_(z), layers_(std::move(layers)), p_(new impl) {
    if (z.T_max < 1 || z.T_max > q4a_moe_share_most || z.k_il < 1 || z.k_il > 8 || z.k0 < z.k_il || layers_.empty()) {
        throw q4::error("q4_dev_moe_share: steps of " + std::to_string(z.T_max) + " inputs of " +
                        std::to_string(z.k_il) + " slots over " + std::to_string(layers_.size()) + " layers");
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
        const layer &      y = layers_[i];
        q4_lane_fast_layer h;
        h.gu_type   = y.gu_type;
        h.down_type = y.down_type;
        h.n_embd    = z.n_embd;
        h.n_ff      = z.n_ff;
        h.n_expert  = (int32_t) y.gate.size();
        h.gate      = y.gate.data();
        h.up        = y.up.data();
        h.down      = y.down.data();
        const std::string why = y.il < 0 || y.up.size() != y.gate.size() || y.down.size() != y.gate.size()
                                    ? std::string("tables of different sizes")
                                    : q4_lane_fast_check(h, z.prec);
        if (!why.empty()) {
            throw q4::error("q4_dev_moe_share: layer " + std::to_string(y.il) + ": " + why);
        }
        if ((size_t) y.il >= index_.size()) {
            index_.resize((size_t) y.il + 1, -1);
        }
        index_[(size_t) y.il] = (int32_t) i;
    }
    seen_.assign(2 * layers_.size(), 0u);
    lane_.reset(new q4_lane_fast(z.n_embd, z.n_ff, z.T_max * z.k_il));
    pool_.reset(new q4_lane_pool(z.threads));

    const auto   lines = [](size_t bytes) { return (bytes + k_line - 1) & ~(k_line - 1); };
    const size_t words = lines((size_t) (z.T_max * z.k0) * 4);
    const size_t rows  = lines((size_t) z.T_max * (size_t) z.n_embd * sizeof(float));
    at_bufs_           = 2 * 2 * layers_.size() * k_line;
    at_wts_            = words;
    at_x_              = at_wts_ + words;
    at_sum_            = at_x_ + rows;
    buf_bytes_        = at_sum_ + rows;
    const size_t n_host = at_bufs_ + 2 * buf_bytes_, at_ones = lines(2 * layers_.size() * sizeof(uint32_t));
    float        ones[8];
    std::fill(ones, ones + 8, 1.0f);
    try {
        host_ = static_cast<uint8_t *>(ops_.alloc(l_.dev, n_host, q4_mem::host_mapped));
        std::memset(host_, 0, n_host);
        dev_  = static_cast<uint8_t *>(ops_.alloc(l_.dev, at_ones + sizeof(ones), q4_mem::device));
        ones_ = reinterpret_cast<float *>(dev_ + at_ones);
        ops_.fill(l_, dev_, 0, at_ones);
        ops_.copy(l_, ones_, ones, sizeof(ones));
        ops_.sync(l_);
        p_->thread = std::thread([this] { serve(); });
    } catch (...) {
        ops_.release(l_.dev, dev_, q4_mem::device);
        ops_.release(l_.dev, host_, q4_mem::host_mapped);
        throw;
    }
}

q4_moe_share::~q4_moe_share() {
    p_->cancel.store(true);
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->stop = true;
    }
    p_->cv.notify_all();
    p_->thread.join();
    for (const auto & b : {std::make_pair(dev_, q4_mem::device), std::make_pair(host_, q4_mem::host_mapped)}) {
        try {
            ops_.release(l_.dev, b.first, b.second);
        } catch (...) {
        }
    }
}

void q4_moe_share::set_slots(int32_t decode, int32_t prompt) {
    m_        = std::max(0, std::min(decode, z_.k_il));
    m_prompt_ = std::max(0, std::min(prompt, z_.k_il));
}

size_t q4_share_fastest(std::vector<q4_share_choice> & c, const std::function<double(const q4_share_choice &)> & probe,
                        const std::function<void()> & every_round) {
    constexpr int                    k_least = 3, k_most = 12;  // rounds
    std::vector<std::vector<double>> took(c.size());            // each choice's samples
    const auto                       least = [&] {
        double s = c[0].s;
        for (const q4_share_choice & o : c) {
            s = std::min(s, o.s);
        }
        return s;
    };
    for (int round = 0; round < k_most; ++round) {
        // (the first rounds have too few samples to tell a slow choice from an unlucky one)
        const double limit  = round == 0 ? 0.0 : (round < k_least ? 2.0 : 1.25) * least();
        bool         agreed = round >= k_least;
        for (size_t i = 0; i < c.size() && agreed; ++i) {
            std::vector<double> t = took[i];
            const auto          half = t.begin() + (ptrdiff_t) (t.size() / 2);
            std::nth_element(t.begin(), half, t.end());
            agreed = c[i].s > limit || *half <= 1.1 * c[i].s;
        }
        if (agreed) {
            break;
        }
        for (size_t i = 0; i < c.size(); ++i) {
            if (round > 0 && c[i].s > limit) {
                continue;
            }
            const double s = probe(c[i]);
            took[i].push_back(s);
            c[i].s = round == 0 ? s : std::min(c[i].s, s);
        }
        if (every_round) {
            every_round();
        }
    }
    size_t best = 0;
    for (size_t i = 1; i < c.size(); ++i) {
        best = c[i].s < c[best].s ? i : best;
    }
    return best;
}

void q4_moe_share::set_threads(int32_t n) {
    pool_.reset();
    pool_.reset(new q4_lane_pool(n));
}

int32_t q4_moe_share::slots(int32_t il, int64_t T, int32_t which) const {
    return il >= 0 && (size_t) il < index_.size() && index_[(size_t) il] >= 0 && T == open_[which] ? slots_of(T) : 0;
}

uint8_t * q4_moe_share::flag(size_t i, int which) const {
    return host_ + 2 * ((size_t) which * layers_.size() + i) * k_line;
}

void q4_moe_share::memory(int32_t il, int32_t which, q4a_moe_share & a) const {
    const size_t    i = (size_t) index_.at((size_t) il);
    uint8_t * const b = buffers(which);
    a.count           = reinterpret_cast<uint32_t *>(dev_) + (size_t) which * layers_.size() + i;
    a.h_ready         = reinterpret_cast<uint32_t *>(flag(i, which));
    a.h_done          = reinterpret_cast<const uint32_t *>(flag(i, which) + k_line);
    a.h_sel           = reinterpret_cast<int32_t *>(b);
    a.h_wts           = reinterpret_cast<float *>(b + at_wts_);
    a.h_x             = reinterpret_cast<float *>(b + at_x_);
    a.h_sum           = reinterpret_cast<const float *>(b + at_sum_);
}

// Layer i of a step: waits for the card's rows, computes, answers. One buffer serves every layer of a step: the card
// sends a layer's rows only after it has taken the sums of the layer before.
void q4_moe_share::serve_layer(size_t i, int which, int32_t T, int32_t m) {
    impl &                p     = *p_;
    const uint8_t * const ready = flag(i, which);
    uint32_t &            seen  = seen_[(size_t) which * layers_.size() + i];
    uint32_t              n     = flag_load(ready);
    while (n == seen && !p.cancel.load(std::memory_order_relaxed)) {
        relax();
        n = flag_load(ready);
    }
    if (n == seen) {
        return;  // (cancelled)
    }
    const auto            t0 = std::chrono::steady_clock::now();
    const layer &         y  = layers_[i];
    const uint8_t * const b  = buffers(which);
    q4_lane_fast_layer    h;
    h.gu_type   = y.gu_type;
    h.down_type = y.down_type;
    h.n_embd    = z_.n_embd;
    h.n_ff      = z_.n_ff;
    h.n_expert  = (int32_t) y.gate.size();
    h.gate      = y.gate.data();
    h.up        = y.up.data();
    h.down      = y.down.data();
    q4_lane_fast_step s;
    s.T   = T;
    s.k   = m;
    s.x   = reinterpret_cast<const float *>(b + at_x_);
    s.xs  = z_.n_embd;
    s.sel = reinterpret_cast<const int32_t *>(b);
    s.ls  = z_.k0;
    s.wts = reinterpret_cast<const float *>(b + at_wts_);
    s.lw  = z_.k0;
    s.y   = reinterpret_cast<float *>(buffers(which) + at_sum_);
    s.ys  = z_.n_embd;
    try {
        lane_->run(h, z_.prec, s, pool_.get());
    } catch (...) {  // the card is answered all the same: it waits, and the step's rows are given up (end)
        std::lock_guard<std::mutex> lk(p.mu);
        p.err = p.err ? p.err : std::current_exception();
    }
    seen = n;
    flag_store(flag(i, which) + k_line, n);
    seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++served_;
}

void q4_moe_share::serve() {
    impl &   p    = *p_;
    uint64_t done = 0;
    for (;;) {
        int32_t T[2], m[2];
        {
            std::unique_lock<std::mutex> lk(p.mu);
            p.cv.wait(lk, [&] { return p.stop || p.step != done; });
            if (p.stop) {
                return;
            }
            done = p.step;
            std::copy(p.T, p.T + 2, T);
            std::copy(p.m, p.m + 2, m);
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            for (int which = 0; which < 2; ++which) {
                if (T[which] > 0 && !p.cancel.load(std::memory_order_relaxed)) {
                    serve_layer(i, which, T[which], m[which]);
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(p.mu);
            p.idle = true;
        }
        p.cv.notify_all();
    }
}

// Waits until the host has served the step's layers. It looks after the device meanwhile, which throws here when it has
// failed; and when the device is through and the host still waits for a layer, the step was not queued to its end.
void q4_moe_share::wait_idle() {
    const auto idle_within = [&](int ms) {  // asleep: every CPU thread may be at work on the experts
        std::unique_lock<std::mutex> lk(p_->mu);
        return p_->cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return p_->idle; });
    };
    if (idle_within(100)) {
        return;
    }
    const int ev = ops_.event_record(l_);
    try {
        for (bool through = false; !idle_within(through ? 1000 : 100);) {
            if (through) {
                throw q4::error("q4_dev_moe_share: the device is through with a step, and the host waits for a layer");
            }
            through = ops_.event_done(ev);
        }
    } catch (...) {
        ops_.event_free(ev);
        throw;
    }
    ops_.event_free(ev);
}

void q4_moe_share::begin(int32_t T, int32_t T2) {
    end();
    const int32_t t[2] = {T, T2}, m[2] = {slots_of(T), T2 > 0 ? slots_of(T2) : 0};
    if (m[0] == 0 && m[1] == 0) {
        return;
    }
    if (T < 1 || T > z_.T_max || T2 < 0 || T2 > z_.T_max || m[0] == 0 || (T2 > 0 && m[1] == 0)) {
        throw q4::error("q4_dev_moe_share: a step of " + std::to_string(T) + " and " + std::to_string(T2) + " inputs");
    }
    std::copy(t, t + 2, open_);
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        std::copy(t, t + 2, p_->T);
        std::copy(m, m + 2, p_->m);
        p_->err  = nullptr;
        p_->idle = false;
        ++p_->step;
    }
    p_->cv.notify_all();
}

void q4_moe_share::end() {
    wait_idle();
    open_[0] = open_[1] = 0;
    std::exception_ptr e;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        std::swap(e, p_->err);
    }
    if (e) {
        std::rethrow_exception(e);
    }
}

void q4_moe_share::abort() noexcept {
    open_[0] = open_[1] = 0;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (p_->idle) {
            p_->err = nullptr;
            return;
        }
    }
    p_->cancel.store(true);
    {
        std::unique_lock<std::mutex> lk(p_->mu);
        p_->cv.wait(lk, [&] { return p_->idle; });
    }
    const auto every = [&](const std::function<void(uint8_t *, uint32_t &)> & fn) {  // (the card's flag, the count)
        for (int which = 0; which < 2; ++which) {
            for (size_t i = 0; i < layers_.size(); ++i) {
                fn(flag(i, which), seen_[(size_t) which * layers_.size() + i]);
            }
        }
    };
    // A layer sent after the host left is one count ahead: with that number there its join does not wait. (Nor does the
    // join of a layer the host has answered, which may not have read that yet: any number from its own on will do.)
    every([](uint8_t * f, uint32_t & seen) { flag_store(f + k_line, seen + 1); });
    try {
        ops_.sync(l_);
    } catch (...) {
    }
    every([](uint8_t * f, uint32_t & seen) {
        seen = flag_load(f);
        flag_store(f + k_line, seen);
    });
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->err = nullptr;
    p_->cancel.store(false);
}
