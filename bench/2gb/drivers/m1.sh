#!/bin/bash
# m1.sh - stage M1: every CTest test of Maya's full CPU-only build (277 at v1.2.35, maya-test-inventory.md 2.1).
#
#   build:  cmake -S $MAYA_DIR -B $MB/build-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON
#           (CUDA, HIP and SYCL explicitly off; Python = the test venv), then the whole tree with BUILD_JOBS jobs
#   run:    ctest --output-on-failure --timeout 900 --parallel 4 --output-junit junit.xml   (Maya CI's settings)
#           then each failed test once more, alone (rerun.xml)
#   needs:  the tiny Qwen4 models (made here when missing: plan P7)
# Test programs that Maya's CMake leaves out of a plain build (EXCLUDE_FROM_ALL) are then built by name.
# A target that fails to build does not stop M1: ninja keeps going (-k 0), the failures are listed in
# build-failures.txt, STATUS says how many, and the tests whose program is missing are recorded as not run.
# Results: $MB/results/M1/<time>/ : STATUS, env.txt, log.txt, configure.log, build.log, build-failures.txt, ctest.log, junit.xml,
#          rerun.xml, results.csv (one row per test).
# Options (environment): CTEST_REGEX=<regex> runs only the matching tests (a partial run: env.txt records it);
#          M1_SKIP_BUILD=1 reuses the build tree as it is (env.txt records it).
STAGE=M1
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"
need_tools cmake ninja c++

B="$MB/build-tests"
ensure_tiny_models
if [ "${M1_SKIP_BUILD:-0}" = 1 ] && [ -f "$B/CTestTestfile.cmake" ]; then
    say "M1_SKIP_BUILD=1: the build tree is reused as it is"
else
    cmake_configure "$MAYA_DIR" "$B" -DMAYA_BUILD_TESTS=ON
    KEEP_GOING=1 cmake_build "$B"
    build_test_programs "$B"
fi
"$PY" -c 'import sys' || fail_stage "test venv unusable"
ctest --test-dir "$B" -N > "$R/ctest-list.txt" 2>&1
say "$(tail -1 "$R/ctest-list.txt")"
ctest_run "$B"
stage_end
