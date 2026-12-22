#!/bin/bash
# m6.sh - stage M6: the script checks of Maya's CI (.github/workflows/tests.yml), in its order:
#   01 tools/check_hip_compat.py                       the AMD build's CUDA names all mapped
#   02 unittest tools.test_intel_src_pass              Intel Arc SYCL source pass
#   03 tools/qwen4/parity_inventory.py --check --qwen4-doc-only
#   04 tools/qwen4/make_tiny_gguf.py ... --check       the tiny Qwen4 models against tests/qwen4moe/tiny_manifest.json
#   05 unittest serve.test_qwen4moe_contract serve.test_qwen4moe_cli serve.test_qwen4moe_multi
#                                                      the serve contract on the built engine (M1's maya-qwen4moe) and
#                                                      bench/qwen4moe/q4tiny-full.gguf; 10 minutes, as CI
#   06 tools/check_qwen4moe_clean.py                   the clean-room guard
# 02 and 05 run through lib/unit_json.py, so each of their tests has its own row; a check that fails runs once more.
# Needs M1's build ($MB/build-tests) for the engine.
STAGE=M6
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"

eng=$(find "$MB/build-tests" -maxdepth 3 -type f -name maya-qwen4moe -perm -u+x 2>/dev/null | head -1)
[ -n "$eng" ] || fail_stage "no maya-qwen4moe in $MB/build-tests: run m1.sh first"
say "engine: $eng"
ensure_tiny_models

J="$R/json"; JR="$R/json-rerun"; mkdir -p "$J" "$JR"
: > "$R/steps.tsv"

check() {   # check NN NAME SECONDS cmd...   (a script check: one row)
    local nn=$1 name=$2 secs=$3; shift 3
    local t0=$SECONDS rc
    ( cd "$MAYA_DIR" && run_logged "$R/$nn.log" "$secs" "$@" ); rc=$?
    if [ "$rc" != 0 ]; then
        ( cd "$MAYA_DIR" && run_logged "$R/$nn-rerun.log" "$secs" "$@" ); local rr=$?
        say "$nn $name: exit code $rc, rerun $rr"
        name="$name [rerun exit code $rr]"
    else
        say "$nn $name: exit code 0"
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$nn" "$name" "$rc" "$((SECONDS - t0))" "$R/$nn.log" >> "$R/steps.tsv"
}
units() {   # units NN SECONDS names...       (unittest names: one row per test, failures rerun alone)
    local nn=$1 secs=$2; shift 2
    local rc
    ( cd "$MAYA_DIR" && run_logged "$R/$nn.log" "$secs" "$PY" -X faulthandler "$LIB/unit_json.py" --json "$J/$nn.json" "$@" ); rc=$?
    say "$nn unittest $*: exit code $rc"
    if [ "$rc" != 0 ]; then
        "$PY" -I - "$J/$nn.json" > "$R/$nn-failed.txt" <<'EOF'
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    rows = []
for r in rows:
    if r["result"] in ("failed", "error", "unexpected_success") and not r["id"].startswith("unittest.loader"):
        print(r["id"])
EOF
        if [ -s "$R/$nn-failed.txt" ]; then
            # shellcheck disable=SC2046
            ( cd "$MAYA_DIR" && run_logged "$R/$nn-rerun.log" "$secs" "$PY" -X faulthandler "$LIB/unit_json.py" \
                --json "$JR/$nn.json" $(cat "$R/$nn-failed.txt") )
            say "$nn rerun of $(wc -l < "$R/$nn-failed.txt") failed tests: exit code $?"
        fi
        if [ ! -s "$J/$nn.json" ]; then
            printf '%s\t%s\t%s\t%s\t%s\n' "$nn" "unittest $* (no per-test results)" "$rc" "" "$R/$nn.log" >> "$R/steps.tsv"
        fi
    fi
}

check 01 "tools/check_hip_compat.py" 900 "$PY" tools/check_hip_compat.py
units 02 900 tools.test_intel_src_pass
check 03 "tools/qwen4/parity_inventory.py --check --qwen4-doc-only" 900 "$PY" tools/qwen4/parity_inventory.py --check --qwen4-doc-only
check 04 "tools/qwen4/make_tiny_gguf.py --check tests/qwen4moe/tiny_manifest.json" 1800 \
    "$PY" tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --check tests/qwen4moe/tiny_manifest.json
MAYA_TEST_Q4_ENGINE="$eng" MAYA_TEST_Q4_GGUF="$MAYA_DIR/bench/qwen4moe/q4tiny-full.gguf" \
    units 05 600 serve.test_qwen4moe_contract serve.test_qwen4moe_cli serve.test_qwen4moe_multi
check 06 "tools/check_qwen4moe_clean.py" 900 "$PY" tools/check_qwen4moe_clean.py

"$PY" -I "$LIB/collect.py" steps "$R/steps.tsv" --stage M6 --out "$R/results-checks.csv" | tee -a "$R/log.txt"
"$PY" -I "$LIB/collect.py" json "$J" --rerun "$JR" --stage M6 --out "$R/results-unittest.csv" | tee -a "$R/log.txt"
"$PY" -I "$LIB/collect.py" merge "$R/results-checks.csv" "$R/results-unittest.csv" --out "$R/results.csv" | tee -a "$R/log.txt"
stage_end
