// Project Maya - qwen4moe
//
// q4_real_aside.cpp: sequences set aside in the GPU backend (seq_park) on a real card, tests/qwen4moe/q4t_aside.h with
// sequences of up to four KV pages: the lengths around a page's end and inside a group of four tokens, with the MTP
// block where the model has one. On the tiny models of bench/qwen4moe. A CTest on a CUDA or HIP build
// (q4_gpu_test_aside_device, cmake/qwen4moe.cmake).
// usage: q4_real_aside [--skip-if-no-device]. exit 1 on a failed check, 77 when nothing was tested.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4t_aside.h"

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool skip = argc == 2 && std::string(argv[1]) == "--skip-if-no-device";
    if (argc > 1 && !skip) {
        std::fprintf(stderr, "usage: q4_real_aside [--skip-if-no-device]\n");
        return 2;
    }
    try {
        if (q4::make_gpu_dev_ops(q4::gpu_backend_options{})->n_devices() <= 0) {
            throw q4::error("no GPU device available");
        }
    } catch (const std::exception & e) {
        std::printf("q4_real_aside: %s (%s)\n", skip ? "skipped" : "RESULT: FAIL", e.what());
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
            q4t::aside_cases(file, {1024, {1, 2, 5, 255, 256, 257, 700}, 600, 520, 1000}, rep);
        } catch (const std::exception & e) {
            rep.check(false, std::string(name) + " threw: " + e.what());
        }
        std::printf("%s: %d checks so far, %d failed\n", name, rep.checks, rep.fails);
    }
    std::printf("q4_real_aside: %s\n", rep.fails ? "RESULT: FAIL" : rep.checks ? "RESULT: ok" : "skipped");
    return rep.fails ? 1 : rep.checks ? 0 : 77;
}
