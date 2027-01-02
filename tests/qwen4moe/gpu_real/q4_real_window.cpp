// Project Maya - qwen4moe
//
// q4_real_window.cpp: drafting on a card without room, tests/qwen4moe/q4t_window.h on a real card: verify windows that
// note the drafts' changes, an MTP block whose head is shared with the CPU, drafts begun before their token is known,
// and what is picked from that head's rows. On the tiny models of bench/qwen4moe. A CTest on a CUDA build
// (q4_gpu_test_window_device, cmake/qwen4moe.cmake).
// usage: q4_real_window [--skip-if-no-device]. exit 1 on a failed check, 77 when nothing was tested.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4t_window.h"

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool skip = argc == 2 && std::string(argv[1]) == "--skip-if-no-device";
    if (argc > 1 && !skip) {
        std::fprintf(stderr, "usage: q4_real_window [--skip-if-no-device]\n");
        return 2;
    }
    try {
        if (q4::make_gpu_dev_ops(q4::gpu_backend_options{})->n_devices() <= 0) {
            throw q4::error("no GPU device available");
        }
    } catch (const std::exception & e) {
        std::printf("q4_real_window: %s (%s)\n", skip ? "skipped" : "RESULT: FAIL", e.what());
        return skip ? 77 : 1;
    }
    q4t::aside_report rep;
    for (const char * name : {"q4tiny-sparse", "q4tiny-full"}) {
        const std::string file = std::string("bench/qwen4moe/") + name + ".gguf";
        if (!std::ifstream(file)) {
            std::printf("%s is not there: not tested\n", file.c_str());
            continue;
        }
        try {
            q4t::window_cases(file, rep);
            q4t::ahead_cases(file, rep);
            q4t::picks_cases(file, rep);
        } catch (const std::exception & e) {
            rep.check(false, std::string(name) + " threw: " + e.what());
        }
        std::printf("%s: %d checks so far, %d failed\n", name, rep.checks, rep.fails);
    }
    std::printf("q4_real_window: %s\n", rep.fails ? "RESULT: FAIL" : rep.checks ? "RESULT: ok" : "skipped");
    return rep.fails ? 1 : rep.checks ? 0 : 77;
}
