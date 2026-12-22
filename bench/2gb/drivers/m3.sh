#!/bin/bash
# m3.sh - stage M3: Mistral 5 Nano (NemoChonk) engine tests, from Maya's standalone tests/nemochonk build.
#   13 CTest tests (nc_test_*: three of them run the Python scripts test_engine.py, test_ablate_engine.py and
#   test_slot_keep.py), then the script tests/nemochonk/test_kv_dynamic.py with --backend cpu, which no build
#   registers. All on the tiny synthetic NemoChonk models the tests make themselves; no model files.
#
#   build:  cmake -S $MAYA_DIR/tests/nemochonk -B $MB/build-ncsa, the whole tree
#   run:    ctest (as M1), then test_kv_dynamic.py --engine <maya-nemochonk> --backend cpu (30 min limit)
STAGE=M3
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"
need_tools cmake ninja c++

B="$MB/build-ncsa"
cmake_configure "$MAYA_DIR/tests/nemochonk" "$B"
cmake_build "$B"
build_test_programs "$B"
ctest_run "$B"
mv "$R/results.csv" "$R/results-ctest.csv"

eng=$(find "$B" -maxdepth 2 -type f -name maya-nemochonk -perm -u+x | head -1)
t0=$SECONDS
if [ -n "$eng" ]; then
    say "test_kv_dynamic.py --backend cpu with $eng"
    ( cd "$MAYA_DIR" && run_logged "$R/kv_dynamic.log" 1800 "$PY" tests/nemochonk/test_kv_dynamic.py --engine "$eng" --backend cpu )
    rc=$?
else
    echo "+ no maya-nemochonk binary in $B" > "$R/kv_dynamic.log"; rc=127
fi
say "test_kv_dynamic.py exit code $rc"
printf '01\ttests/nemochonk/test_kv_dynamic.py --backend cpu\t%s\t%s\t%s\n' "$rc" "$((SECONDS - t0))" "$R/kv_dynamic.log" > "$R/steps.tsv"
"$PY" -I "$LIB/collect.py" steps "$R/steps.tsv" --stage M3 --out "$R/results-script.csv" | tee -a "$R/log.txt"
"$PY" -I "$LIB/collect.py" merge "$R/results-ctest.csv" "$R/results-script.csv" --out "$R/results.csv" | tee -a "$R/log.txt"
stage_end
