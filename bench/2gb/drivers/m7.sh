#!/bin/bash
# m7.sh - stage M7: Maya's Python tests (about 4,015 at v1.2.35; maya-test-inventory.md section 3).
#
#   1. serve/test_*.py   as CI: lib/pyrun.py --suite serve --workers 4 --top .
#   2. tools/test_*.py   as CI: lib/pyrun.py --suite tools --workers 4
#   3. every other folder with test_*.py files (tools/*/, tests/, tests/qwen4moe/, tests/nemochonk/; CI does not
#      run these): lib/pyrun.py --suite <folder> --workers 4
#   4. tests/inkling2_ref_test.py, only when M7_INKLING_PYTHONPATH is set (it needs transformers (main) and
#      llama.cpp's gguf-py on PYTHONPATH, and torch in the test venv); otherwise recorded as not run.
# Each module runs alone in its worker with its own HOME and TMPDIR, 600 s at most (CI's runner). A module with a
# failed test runs once more, alone, after its suite (rerun column).
# The test scripts named *_test.py (tools/ds4, tools/hy4) need model packs: not run (inventory, "No").
# Option: M7_SUITES="serve tools" runs only those suites (a partial run: env.txt records it).
STAGE=M7
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"

cd "$MAYA_DIR" || fail_stage "cannot enter $MAYA_DIR"
others=$(find tools tests -mindepth 1 -name 'test_*.py' -not -path '*/__pycache__/*' -printf '%h\n' | sort -u \
    | grep -v -x 'tools')
suites="${M7_SUITES:-serve tools $others}"
say "suites: $(echo $suites)"
parts=()
for s in $suites; do
    [ -d "$s" ] || { say "no folder $s: skipped"; continue; }
    tag=$(echo "$s" | tr '/' '_')
    out="$R/py/$tag"; top=(); [ "$s" = serve ] && top=(--top .)
    say "suite $s"
    "$PY" "$LIB/pyrun.py" --py "$PY" --suite "$s" --workers 4 "${top[@]}" --out "$out" > "$R/py-$tag.log" 2>&1
    rc=$?
    say "suite $s: exit code $rc ($(tail -1 "$R/py-$tag.log"))"
    if [ "$rc" != 0 ]; then
        failed=$(awk -F, 'NR>1 && $3!="0"{print $2}' "$out/modules.csv" | paste -sd, -)
        if [ -n "$failed" ]; then
            say "rerun alone: $failed"
            "$PY" "$LIB/pyrun.py" --py "$PY" --suite "$s" --workers 1 "${top[@]}" --out "$out/rerun" --only "$failed" \
                > "$R/py-$tag-rerun.log" 2>&1
            say "rerun: $(tail -1 "$R/py-$tag-rerun.log")"
        fi
    fi
    "$PY" -I "$LIB/collect.py" json "$out" --rerun "$out/rerun" --stage M7 --out "$out/results.csv" | tee -a "$R/log.txt"
    parts+=("$out/results.csv")
done

# 4. the optional reference test
t0=$SECONDS
if [ -n "${M7_INKLING_PYTHONPATH:-}" ]; then
    PYTHONPATH="$M7_INKLING_PYTHONPATH" run_logged "$R/inkling2_ref_test.log" 3600 "$PY" tests/inkling2_ref_test.py
    rc=$?
else
    echo "not run: M7_INKLING_PYTHONPATH not set (needs transformers main and llama.cpp gguf-py)" > "$R/inkling2_ref_test.log"
    rc=77
fi
say "tests/inkling2_ref_test.py: exit code $rc"
printf '01\ttests/inkling2_ref_test.py\t%s\t%s\t%s\n' "$rc" "$((SECONDS - t0))" "$R/inkling2_ref_test.log" > "$R/steps.tsv"
"$PY" -I "$LIB/collect.py" steps "$R/steps.tsv" --stage M7 --out "$R/results-inkling.csv" > /dev/null
parts+=("$R/results-inkling.csv")

"$PY" -I "$LIB/collect.py" merge "${parts[@]}" --out "$R/results.csv" | tee -a "$R/log.txt"
stage_end
