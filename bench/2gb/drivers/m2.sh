#!/bin/bash
# m2.sh - stage M2: the two tests only Maya's standalone Qwen4 build registers.
#   q4_golden       tools/qwen4/golden.py (Maya's quant quality gate) against llama.cpp's logits of the tiny model,
#                   and the engine's --kld / --kld-save path on bench/qwen4moe/q4tiny-full.gguf
#   q4_real_oracle  the CPU reference on the real Qwen4-35B-A3B UD-IQ1_S file against llama.cpp's goldens
#                   (tests/qwen4moe/real_oracle). Its own timeout: 1,800 s.
#
#   build:  cmake -S $MAYA_DIR/tests/qwen4moe -B $MB/build-q4sa (targets maya-qwen4moe and q4_real_forced only)
#   run:    ctest -R '^(q4_golden|q4_real_oracle)$', then each failed test once more, alone
#   needs:  Q4_REAL=<path to Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf>, with part 2 beside it under its
#           -00002-of-00002 name (plan P8: unsloth revision 85a51187...). Without it q4_real_oracle reports
#           "skipped" (its exit code 77), as Maya made it to; the size of part 1 is checked here, the sha256 of both
#           parts by the test itself.
STAGE=M2
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"
need_tools cmake ninja c++

if [ -n "${Q4_REAL:-}" ]; then
    [ -f "$Q4_REAL" ] || fail_stage "Q4_REAL=$Q4_REAL does not exist"
    sz=$(stat -L -c %s "$Q4_REAL")
    [ "$sz" = 9752076384 ] || fail_stage "Q4_REAL is $sz bytes; UD-IQ1_S part 1 is 9,752,076,384 (real_oracle/README.md)"
    p2="${Q4_REAL/-00001-of-00002.gguf/-00002-of-00002.gguf}"
    [ -f "$p2" ] || fail_stage "part 2 not found beside part 1: $p2"
    export MAYA_TEST_Q4_REAL="$Q4_REAL"
    say "real file: $Q4_REAL (+ $(basename "$p2"))"
else
    say "Q4_REAL not set: q4_real_oracle will report skipped"
fi

B="$MB/build-q4sa"
ensure_tiny_models
cmake_configure "$MAYA_DIR/tests/qwen4moe" "$B"
cmake_build "$B" maya-qwen4moe q4_real_forced
CTEST_REGEX='' ctest_run "$B" -R '^(q4_golden|q4_real_oracle)$'
stage_end
