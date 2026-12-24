// Project Maya - qwen4moe
//
// tests/qwen4moe/gpu/test_lane_fast.cpp on a card: the routed experts the host computes (q4_dev_lane_fast.h) against
// the passes the card runs itself. The emulation runs the same cases, but not the card's own integer dot products,
// conversions and divisions.
#define Q4T_LINKED_LAUNCHERS 1
#include "../gpu/test_lane_fast.cpp"
