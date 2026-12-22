#!/bin/bash
# lib/llama_quantize.sh - builds llama.cpp's llama-quantize at c1ba741d, CPU only, into $MB/llama.cpp-c1ba741d, for the
# quantized tiny Qwen4 models (lib/common.sh, ensure_tiny_models). c1ba741d is the commit Maya's
# tests/qwen4moe/tiny_manifest.json names as its specification; the manifest's quantized copies match its
# llama-quantize bit for bit, while llama.cpp 3cf0325 (setup.py's pin, the fork's build) gives 8 of the 20 different
# bits (checked on 21 December 2026). Same preflight checks as a stage (lock, idle, clocks); results in
# $MB/results/LQ/<time>/. It downloads the llama.cpp source from GitHub.
#   then:  export LLAMA_QUANTIZE=$MB/llama.cpp-c1ba741d/build/bin/llama-quantize
STAGE=LQ
# shellcheck source=lib/common.sh
. "$(dirname "$0")/common.sh"
stage_begin "$@"
need_tools git cmake ninja c++
C=c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06
D="$MB/llama.cpp-c1ba741d"
if [ ! -d "$D/.git" ]; then
    git init -q "$D" && git -C "$D" remote add origin https://github.com/ggml-org/llama.cpp || fail_stage "git init failed"
fi
run_logged "$R/fetch.log" 1800 git -C "$D" fetch -q --depth 1 origin "$C" || fail_stage "fetch failed: see fetch.log"
git -C "$D" checkout -q FETCH_HEAD || fail_stage "checkout failed"
[ "$(git -C "$D" rev-parse HEAD)" = "$C" ] || fail_stage "not at $C"
run_logged "$R/configure.log" 1800 cmake -S "$D" -B "$D/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DGGML_CUDA=OFF || fail_stage "configure failed: see configure.log"
run_logged "$R/build.log" 3600 cmake --build "$D/build" --target llama-quantize --parallel "$BUILD_JOBS" \
    || fail_stage "build failed: see build.log"
echo "llama-quantize: $D/build/bin/llama-quantize (llama.cpp $C)" >> "$R/env.txt"
say "built: export LLAMA_QUANTIZE=$D/build/bin/llama-quantize"
stage_end
