#!/bin/bash
# m0.sh - M0 of the 2gbVramMaya plan (docs/PLAN-2GB.md on branch planner-2gb): maya-qwen4moe built for the GTX 1050
# (sm_61) and its baseline on the 2 GB card. It changes no code: it records what Maya does on this card as it is.
#
# By default it waits until the server is free (WAIT_FOR_FREE=1: no Strata / llama.cpp / Maya engine process and the
# load under 1.0 for FREE_QUIET s, then the lock only if free), so it can be started now and left to run.
#
#   1. card     nvidia-smi: name, memory as the driver reports it, driver; nvcc's version          -> card.txt
#   2. build    Maya's own CI build for CUDA: tools/qwen4/ci/build_backend.sh cuda "61" $MB/build-cu61
#               (maya-qwen4moe, its test programs and the GPU library; Pascal's dedicated kernels)   -> build.log
#   3. tests    ctest on that build: the CPU tests, the CPU-emulated GPU tests and the tests that run on the card,
#               then each failure again alone                                                        -> results.csv
#   4. tiny     maya-qwen4moe --backend cuda on the tiny model: the engine's fixed use of the card (context, scratch,
#               graphs), from nvidia-smi sampled every 100 ms less the idle use                      -> tiny/*
#   5. models   each Qwen4 file of the fork (UD-IQ2_XS first), started as it is with --backend cuda, --ctx 4096,
#               the prompt p2 and 32 greedy tokens: what Maya prints (its plan, or the refusal and its numbers), the
#               exit code, the card's and the process's peak memory                                  -> baseline.csv, models/*
#               The files are read through symlinks in $MB/models/, so nothing is written beside the fork's files.
#
# Options (environment): M0_MODELS="UD-IQ2_XS UD-Q2_K_XL ..." (default: the four the fork has, those present),
#   M0_MODEL_DIR (default ~/2gbvram/models), M0_PROMPT (default ~/2gbvram/m5/p2.ids), M0_REF (default
#   ~/2gbvram/m5/ref-p2.ids), CUDACXX / CUDAHOSTCXX (passed to Maya's build script), WAIT_FOR_FREE=0 to refuse
#   instead of waiting. CTEST_JOBS (default 1 here).
# Checked before the wait: the tools, gguf-py, the clocks, and a host compiler that nvcc takes (host-compiler.txt).
STAGE=M0
: "${WAIT_FOR_FREE:=1}"
: "${CTEST_JOBS:=1}"   # one test at a time: some run on the card, and 2 GB does not hold several
export GPU_EXPECTED=1 WAIT_FOR_FREE CTEST_JOBS
. "$(dirname "$0")/lib/common.sh"

# The host compiler: one that nvcc compiles and links a CUDA program for sm_61 with. nvcc 12.4 does not take g++ 15,
# Ubuntu 26.04's default, and Maya's build script tries only the default compilers. CUDAHOSTCXX set by hand is
# checked the same way. Maya's script uses it for the C++ files too.
pick_host_compiler() {
    local nvcc="${CUDACXX:-$(command -v nvcc || true)}" d c cands
    if [ -z "$nvcc" ] && [ -x /usr/local/cuda/bin/nvcc ]; then nvcc=/usr/local/cuda/bin/nvcc; fi
    [ -n "$nvcc" ] || refuse "no nvcc (CUDA 12.x toolkit; Ubuntu: nvidia-cuda-toolkit), or set CUDACXX"
    d=$(mktemp -d) || refuse "mktemp failed"
    printf '#include <string>\n#include <cstdio>\n__global__ void k(int * p) { *p = 1; }\nint main() { std::string s("x"); std::printf("%%s", s.c_str()); return 0; }\n' > "$d/probe.cu"
    cands="${CUDAHOSTCXX:-c++ g++-14 g++-13 g++-12 g++-11}"
    for c in $cands; do
        c=$(command -v "$c") || continue
        echo "== $nvcc -ccbin $c" >> "$R/host-compiler.txt"
        if "$nvcc" --generate-code=arch=compute_61,code=sm_61 -ccbin "$c" "$d/probe.cu" -o "$d/probe" >> "$R/host-compiler.txt" 2>&1; then
            rm -rf "$d"; export CUDAHOSTCXX="$c"
            say "host compiler for nvcc: $c ($("$c" --version | head -1))"
            return
        fi
    done
    rm -rf "$d"
    refuse "nvcc ($nvcc) takes none of: $cands (host-compiler.txt). Install g++-13, or set CUDAHOSTCXX"
}
stage_preflight() {
    need_tools cmake ninja c++ nvidia-smi
    pick_host_compiler
}
stage_begin "$@"

: "${M0_MODEL_DIR:=$HOME/2gbvram/models}"
: "${M0_PROMPT:=$HOME/2gbvram/m5/p2.ids}"
: "${M0_REF:=$HOME/2gbvram/m5/ref-p2.ids}"
: "${M0_MODELS:=UD-IQ2_XS UD-Q2_K_XL UD-Q3_K_XL UD-Q4_K_M}"

# ---- 1. the card ----
{
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,pci.bus_id --format=csv
    echo "compute apps: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
    echo "nvcc: $( (command -v nvcc >/dev/null && nvcc --version) 2>&1 | tail -2 | tr '\n' ' ')"
} > "$R/card.txt" 2>&1
IDLE_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
say "card: $(sed -n 2p "$R/card.txt"); idle use ${IDLE_MIB} MiB"

# ---- 2. build (Maya's CI script, unchanged) ----
B="$MB/build-cu61"
ensure_tiny_models
say "build: tools/qwen4/ci/build_backend.sh cuda 61 $B"
t0=$SECONDS
# with the test venv active, so CMake's Python (the tests written in Python) is the venv's, as in M1-M7
( cd "$MAYA_DIR" && VIRTUAL_ENV="$(dirname "$(dirname "$PY")")" PATH="$(dirname "$PY"):$PATH" Q4_CI_JOBS="$BUILD_JOBS" \
    run_logged "$R/build.log" 14400 bash tools/qwen4/ci/build_backend.sh cuda "61" "$B" )
rc=$?
echo "build seconds: $((SECONDS - t0)), exit code $rc" >> "$R/env.txt"
cp "$B/q4-ci-summary.txt" "$R/" 2>/dev/null
say "build exit code $rc: $(cat "$B/q4-ci-summary.txt" 2>/dev/null)"
ENG=$(find "$B" -maxdepth 2 -type f -name maya-qwen4moe -perm -u+x | head -1)
[ -n "$ENG" ] || fail_stage "maya-qwen4moe was not built: see build.log"
"$ENG" --version > "$R/engine-version.txt" 2>&1
"$ENG" --backends >> "$R/engine-version.txt" 2>&1
say "engine: $ENG ($(head -1 "$R/engine-version.txt"); backends: $(tail -1 "$R/engine-version.txt"))"
grep -qw cuda "$R/engine-version.txt" || fail_stage "the engine has no cuda backend: see build.log"
# The engine is there, but a step of Maya's script failed: say which and go on. At 51748ca its kernel lint fails on
# q4g_fitq.cu:1142 (FITQ, a style rule) while every kernel compiles for sm_61.
if [ "$rc" != 0 ]; then
    { cat "$B/q4-ci-summary.txt"; grep -E -A1 "lint: .*(has|uses) |FAILED" "$R/build.log"; } > "$R/build-failures.txt" 2>/dev/null
    BUILD_FAILURES=1
    say "a step of Maya's build script failed, the engine is built: going on (build-failures.txt)"
fi

# ---- 3. tests ----
build_test_programs "$B"
ctest_run "$B"
mv "$R/results.csv" "$R/results-ctest.csv"

# A run of the engine with the card's memory sampled every 100 ms and the process's peak RSS.
engine_run() {   # engine_run OUTDIR SECONDS args...
    local d=$1 secs=$2; shift 2
    mkdir -p "$d"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$d/vram.txt" 2>/dev/null &
    local mon=$! t0=$SECONDS rc
    echo "+ $ENG $*" > "$d/cmd.txt"
    timeout --kill-after=30 "$secs" "$ENG" "$@" > "$d/out.txt" 2> "$d/err.txt" &
    local tpid=$! epid="" hwm=0 v
    while kill -0 "$tpid" 2>/dev/null; do   # the engine's peak resident memory (VmHWM), read while it runs
        [ -n "$epid" ] || epid=$(pgrep -P "$tpid" | head -1)
        if [ -n "$epid" ]; then
            v=$(awk '/^VmHWM/{print $2}' "/proc/$epid/status" 2>/dev/null)
            [ -n "$v" ] && [ "$v" -gt "$hwm" ] && hwm=$v
        fi
        sleep 0.5
    done
    wait "$tpid"; rc=$?
    kill "$mon" 2>/dev/null; wait "$mon" 2>/dev/null
    local peak; peak=$(sort -n "$d/vram.txt" | tail -1)
    RUN_RC=$rc; RUN_SECS=$((SECONDS - t0)); RUN_VRAM=$(( ${peak:-0} - IDLE_MIB )); RUN_RSS=$((hwm / 1024))
}

# ---- 4. the engine's fixed use of the card, on the tiny model ----
say "tiny model: maya-qwen4moe --backend cuda on q4tiny-full.gguf"
engine_run "$R/tiny" 600 --backend cuda --model "$MAYA_DIR/bench/qwen4moe/q4tiny-full.gguf" --ids 1,2,3,4,5,6,7,8 -n 16 --greedy
echo "tiny model: exit code $RUN_RC, card peak over idle ${RUN_VRAM} MiB, RSS ${RUN_RSS} MiB, ${RUN_SECS} s" | tee "$R/tiny/summary.txt" >> "$R/log.txt"
say "$(cat "$R/tiny/summary.txt")"

# ---- 5. each Qwen4 file, as Maya is ----
printf 'model,exit_code,seconds,card_peak_over_idle_mib,rss_peak_mib,tokens_out,p2_tokens_equal_to_reference,first_error_line\n' > "$R/baseline.csv"
[ -f "$M0_PROMPT" ] || say "note: prompt $M0_PROMPT not found: the runs use --ids 1,2,3 instead"
for q in $M0_MODELS; do
    p1="$M0_MODEL_DIR/Qwen4-35B-A3B-$q-00001-of-00002.gguf"
    p2="$M0_MODEL_DIR/Qwen4-35B-A3B-$q-00002-of-00002.gguf"
    if [ ! -e "$p1" ] || [ ! -e "$p2" ]; then say "$q: not in $M0_MODEL_DIR, skipped"; continue; fi
    L="$MB/models/$q"; mkdir -p "$L"
    ln -sfn "$(readlink -f "$p1")" "$L/$(basename "$p1")"
    ln -sfn "$(readlink -f "$p2")" "$L/$(basename "$p2")"
    "$ENG" --model "$L/$(basename "$p1")" --info > "$R/models-$q-info.txt" 2>&1
    if [ -f "$M0_PROMPT" ]; then inp=(--tokens "$M0_PROMPT"); else inp=(--ids "1,2,3"); fi
    say "$q: maya-qwen4moe --backend cuda --ctx 4096, 32 greedy tokens"
    engine_run "$R/models/$q" 1800 --backend cuda --model "$L/$(basename "$p1")" --ctx 4096 "${inp[@]}" -n 32 --greedy
    ntok=$(tr -c '0-9\n' ' ' < "$R/models/$q/out.txt" | wc -w)
    same="-"
    if [ "$RUN_RC" = 0 ] && [ -f "$M0_REF" ] && [ -f "$M0_PROMPT" ]; then
        same=$("$PY" -I - "$R/models/$q/out.txt" "$M0_REF" <<'EOF'
import re, sys
out = [int(x) for x in re.findall(r"-?\d+", open(sys.argv[1]).read())]
ref = [int(x) for x in re.findall(r"-?\d+", open(sys.argv[2]).read())]
n = min(len(out), len(ref))
k = next((i for i in range(n) if out[i] != ref[i]), n)
print(f"{k}/{n} from the start")
EOF
)
    fi
    err=$(grep -m1 -i -E "error|refus|does not fit|out of memory|failed" "$R/models/$q/err.txt" | tr ',' ';' | cut -c1-300)
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$q" "$RUN_RC" "$RUN_SECS" "$RUN_VRAM" "$RUN_RSS" "$ntok" "$same" "$err" >> "$R/baseline.csv"
    say "$q: exit code $RUN_RC, card peak over idle ${RUN_VRAM} MiB, RSS ${RUN_RSS} MiB${err:+, \"$err\"}"
done

"$PY" -I "$LIB/collect.py" merge "$R/results-ctest.csv" --out "$R/results.csv" | tee -a "$R/log.txt"
stage_end
