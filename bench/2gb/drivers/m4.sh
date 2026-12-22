#!/bin/bash
# m4.sh - stage M4: the Qwen4 conversation cache's tests built with AddressSanitizer (q4_test_convo_asan,
# q4_test_serve_asan; Maya's option Q4_KEEP_SANITIZE, off by default).
#
#   build:  cmake -S $MAYA_DIR/tests/qwen4moe -B $MB/build-q4asan -DQ4_KEEP_SANITIZE=ON (the two targets only)
#   run:    ctest -R '_asan$', then each failed test once more, alone
STAGE=M4
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"
need_tools cmake ninja c++

B="$MB/build-q4asan"
ensure_tiny_models
cmake_configure "$MAYA_DIR/tests/qwen4moe" "$B" -DQ4_KEEP_SANITIZE=ON
cmake_build "$B" q4_test_convo_asan q4_test_serve_asan
CTEST_REGEX='' ctest_run "$B" -R '_asan$'
stage_end
