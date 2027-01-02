// Project Maya - qwen4moe
//
// q4_row_best.h - the best of a row of logits, kept while the row is computed: of each part of it as soon as the part
// is there, in any order and on any thread, instead of a pass over the whole row afterwards. For an output head of
// which the CPU computes rows (run_host_head).
//
// The order is that of sampler::sample and sampler::sample_top: the greater logit first, of equal ones the lower id,
// and -0 equal to +0. So the best one is what a greedy sampler without penalties takes from the row, and the best k are
// the list that sample_top wants. A logit that is not finite spoils the row: finite() is false then, the list means
// nothing, and the caller has to look at the row itself.
//
// Host code (q4_core), C++17.

#pragma once

#include "q4_sampler.h"  // top_logit

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

class q4_row_best {
  public:
    static constexpr int32_t K_MAX = 32;

    // A new row, of which the best k are wanted (1 .. K_MAX). No other thread may be in take().
    void start(int32_t k) {
        k_ = std::max(1, std::min(k, K_MAX));
        n_ = 0;
        floor_.store(std::numeric_limits<int32_t>::min(), std::memory_order_relaxed);
        odd_.store(false, std::memory_order_relaxed);
    }

    // The logits of the ids first .. first + n - 1. Each id of the row is to come once. Any number of threads at once.
    void take(const float * x, int32_t first, int32_t n) {
        q4::top_logit mine[K_MAX];  // what of them could be among the best, in order
        int32_t       m   = 0;
        uint32_t      odd = 0;
        for (int32_t b = 0; b < n; b += BLOCK) {
            const int32_t e   = std::min(n, b + BLOCK);
            const int32_t top = block_max(x + b, e - b, odd);
            if (top < floor_.load(std::memory_order_relaxed) || (m == k_ && top < key(mine[m - 1].v))) {
                continue;  // (equal ones can still have a lower id)
            }
            for (int32_t i = b; i < e; ++i) {
                add(mine, m, q4::top_logit{x[i], first + i});
            }
        }
        if (odd != 0) {
            odd_.store(true, std::memory_order_relaxed);
            return;
        }
        if (m == 0) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (int32_t i = 0; i < m && (n_ < k_ || before(mine[i], best_[n_ - 1])); ++i) {
            add(best_, n_, mine[i]);
        }
        if (n_ == k_) {
            floor_.store(key(best_[n_ - 1].v), std::memory_order_relaxed);
        }
    }

    // The best one of what has come so far (id -1: nothing has). Other threads may be in take().
    q4::top_logit so_far() {
        std::lock_guard<std::mutex> lk(mu_);
        return n_ > 0 ? best_[0] : q4::top_logit{0.0f, -1};
    }

    // When the whole row has come: whether every logit was finite, and the best of them, in order (fewer than k only
    // for a shorter row).
    bool                  finite() const { return !odd_.load(std::memory_order_relaxed); }
    int32_t               size() const { return n_; }
    const q4::top_logit & operator[](int32_t i) const { return best_[i]; }

    static bool before(const q4::top_logit & a, const q4::top_logit & b) {
        return a.v > b.v || (a.v == b.v && a.id < b.id);
    }

  private:
    static constexpr int32_t BLOCK = 256;

    // a logit as an integer of the same order, -0 as +0
    static int32_t key(float v) {
        uint32_t u;
        std::memcpy(&u, &v, sizeof u);
        return key_of(u);
    }
    static int32_t key_of(uint32_t u) {
        const uint32_t nought = 0u - (uint32_t) ((u & 0x7fffffffu) != 0);
        const uint32_t k      = (u ^ ((0u - (u >> 31)) & 0x7fffffffu)) & nought;
        int32_t        s;
        std::memcpy(&s, &k, sizeof s);
        return s;
    }

    // The greatest key of a block; odd: not 0 once one of its logits is not finite. (Integer operations alone, which
    // compilers vectorise.)
    static int32_t block_max(const float * x, int32_t n, uint32_t & odd) {
        int32_t  top = std::numeric_limits<int32_t>::min();
        uint32_t bad = 0;
        for (int32_t j = 0; j < n; ++j) {
            uint32_t u;
            std::memcpy(&u, x + j, sizeof u);
            const int32_t k = key_of(u);
            top             = k > top ? k : top;
            bad |= (uint32_t) ((u & 0x7fffffffu) >= 0x7f800000u);
        }
        odd |= bad;
        return top;
    }

    // into a list of the best k_, in order
    void add(q4::top_logit * list, int32_t & n, const q4::top_logit & x) const {
        if (n == k_ && !before(x, list[n - 1])) {
            return;
        }
        int32_t at = n < k_ ? n++ : n - 1;
        for (; at > 0 && before(x, list[at - 1]); --at) {
            list[at] = list[at - 1];
        }
        list[at] = x;
    }

    std::mutex           mu_;
    q4::top_logit        best_[K_MAX];  // under mu_, as n_
    int32_t              n_ = 0, k_ = 1;
    std::atomic<int32_t> floor_{std::numeric_limits<int32_t>::min()};  // the last one's key, once there are k_
    std::atomic<bool>    odd_{false};
};
