// Project Maya - qwen4moe
//
// q4_dev_moe_share.h - the routed experts of a layer computed by the card and the host at the same time
// (docs/qwen4moe/GPU_DESIGN.md 6.2).
//
// A small card holds no routed expert: it reads the ones a token picks from host memory, over a bus several times
// slower than that memory. Here the host computes the first m of a token's k experts from where they lie, while the
// card reads and computes the others and the shared expert. Both use the arithmetic of the card's fast passes
// (q4_dev_lane_fast.h), and the sum over the experts keeps its order, so no bit depends on m.
//
// The two meet twice a layer, through flags in pinned host memory (gpu/q4k_moe_share.h): the card sends the chosen
// experts and the input rows, a thread of the host that waits for them computes and answers, and the card waits for the
// answer. The card's queue never returns to the host for that, so a decode step stays one captured graph.
//
// Two steps of a prompt can run at once (q4_dev_forward_pair), so that the card computes a layer of one while the host
// has the experts of the other. Each has flags and buffers of its own, and the host serves layer 0 of the first, layer
// 0 of the second, layer 1 of the first, and so on.
//
// Host code (q4_core), C++17. No device type appears here.

#pragma once

#include "gpu/q4a_moe_share.h"
#include "q4_dev.h"
#include "q4_dev_lane_fast.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

class q4_lane_pool;  // q4_dev_lane_fitq.h

// What a backend offers beside q4_dev_ops when its kernels can share a layer's experts with the host.
class q4_dev_moe_share_ops {
  public:
    virtual ~q4_dev_moe_share_ops() = default;
    // The precision (1 or 2) of the activation codes when moe_up and moe_down, with the class and the flag of
    // q4_dev_fb::set_fast as they are, compute these experts in the arithmetic of q4_dev_lane_fast.h; 0 when they do
    // not.
    virtual int  moe_codes(const q4_launch & l, const q4a_moe & a) = 0;
    virtual void moe_share_send(const q4_launch & l, const q4a_moe_share & a) = 0;
    virtual void moe_share_join(const q4_launch & l, const q4a_moe_share & a) = 0;
};

// A way to share a token's experts: so many threads of the host, so many experts on it, and the least time it took (s).
struct q4_share_choice {
    int32_t threads = 0, m = 0;
    double  s = 0.0;
};

// Times the choices with `probe` (seconds) and gives the index of the fastest; every_round is called after each round.
// Something else on the machine can slow the host's part for many seconds, by a factor that changes from one sample to
// the next (the system's memory compaction after a start: 1.0 to 2). So the rounds go on until the samples of each
// choice that can still be the best agree, and none is left out for a single bad one. A quiet machine needs three.
size_t q4_share_fastest(std::vector<q4_share_choice> & c, const std::function<double(const q4_share_choice &)> & probe,
                        const std::function<void()> & every_round = {});

class q4_moe_share {
  public:
    // One MoE layer, every expert of which lies in host memory.
    struct layer {
        int32_t                      il = 0;  // the planned layer
        uint32_t                     gu_type = 0, down_type = 0;
        std::vector<const uint8_t *> gate, up, down;  // per expert the host address of its first row
    };
    struct sizes {
        int32_t T_max = 0;            // inputs of a step at most (1 .. q4a_moe_share_most)
        int32_t k0 = 0, k_il = 0;     // slots of an input, and those summed
        int32_t n_embd = 0, n_ff = 0;
        int32_t prec = 0;             // q4_dev_moe_share_ops::moe_codes
        int32_t threads = 0;          // the host's (0: one a physical core; set_threads)
    };

    // Takes the pinned memory and starts the threads. The layers must be in the order a step runs them. Throws
    // q4::error for a layer q4_lane_fast_check refuses.
    q4_moe_share(q4_dev_ops & ops, const q4_launch & l, const sizes & z, std::vector<layer> layers);
    ~q4_moe_share();  // (with the device idle)
    q4_moe_share(const q4_moe_share &)             = delete;
    q4_moe_share & operator=(const q4_moe_share &) = delete;

    // How many of an input's slots the host computes (0: none, every layer is the card's), from the next step on: in
    // steps of up to 8 inputs (decode), and in longer ones (a prompt). A captured step holds the number it was
    // captured with.
    void    set_slots(int32_t decode, int32_t prompt);
    void    set_slots(int32_t m) { set_slots(m, m); }
    int32_t slots() const { return m_; }
    int32_t slots_of(int64_t T) const { return T > 8 ? m_prompt_ : m_; }
    // ... for planned layer il in the step of T inputs (which: 0, or the second of two) that is being queued, between
    // begin() and end(); else 0
    int32_t slots(int32_t il, int64_t T, int32_t which = 0) const;
    // so many threads of the host from the next step on (between steps only)
    void    set_threads(int32_t n);
    int32_t k_il() const { return z_.k_il; }
    int32_t prec() const { return z_.prec; }

    // the memory both sides use for layer il of a step (which: 0, or the second of two): every h_ field and the count
    void          memory(int32_t il, int32_t which, q4a_moe_share & a) const;
    const float * ones() const { return ones_; }  // on the card: eight times 1.0f

    // A step of T inputs is about to be queued: the host will serve its layers one after the other, each once. T2 > 0:
    // two at once, the second of T2 inputs. Waits for a step before it that has not ended.
    void begin(int32_t T, int32_t T2 = 0);
    // The device has run the step, or will without anything more from this thread: waits until the host's part is done
    // and throws what it threw (the rows of the step are worthless then), or the error of a device that has failed and
    // sends nothing more.
    void end();
    // The step was not queued to its end: lets go whatever kernel waits for the host, waits for the device and starts
    // over. Nothing when no step is open.
    void abort() noexcept;

    q4_lane_pool & pool() { return *pool_; }  // (idle between two steps' layers: not to be used while a step runs)
    // the host's time in its part of the layers it served, and their number (to be read when no step is open)
    double   seconds() const { return seconds_; }
    uint64_t served() const { return served_; }

  private:
    struct impl;
    void serve();
    void serve_layer(size_t i, int which, int32_t T, int32_t m);
    void wait_idle();
    // the flag of a layer (index into layers_) that the card writes, the host's is behind it
    uint8_t * flag(size_t i, int which) const;
    // the buffers of a step
    uint8_t * buffers(int which) const { return host_ + at_bufs_ + (size_t) which * buf_bytes_; }

    q4_dev_ops &                  ops_;
    q4_launch                     l_;
    sizes                         z_;
    std::vector<layer>            layers_;
    std::vector<int32_t>          index_;  // [planned layer]: its place in layers_, or -1
    std::vector<uint32_t>         seen_;   // [2][layers_]: the last count the host answered
    int32_t                       m_ = 0, m_prompt_ = 0;
    int32_t                       open_[2] = {0, 0};  // the inputs of the open steps (0: none is)
    uint8_t *                     host_  = nullptr;  // pinned: the flags, then per step sel, wts, x and the sums
    uint8_t *                     dev_   = nullptr;  // on the card: the counts [2][layers_], then the ones
    float *                       ones_  = nullptr;
    size_t                        at_bufs_ = 0, buf_bytes_ = 0;         // the steps' buffers in host_
    size_t                        at_wts_ = 0, at_x_ = 0, at_sum_ = 0;  // ... and what lies where in one
    std::unique_ptr<q4_lane_fast> lane_;
    std::unique_ptr<q4_lane_pool> pool_;
    double                        seconds_ = 0.0;
    uint64_t                      served_  = 0;
    std::unique_ptr<impl>         p_;  // the thread that serves the layers
};
