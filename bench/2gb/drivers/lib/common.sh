# shellcheck shell=bash
# lib/common.sh - shared by the stage drivers m1.sh .. m8.sh (sourced, not run).
#
# What every stage does, in this order (test plan, sections 2, 6, 8 and 10):
#   1. runs in a session of its own (setsid), so an abort stops the stage and everything it started, including
#      commands under `timeout`, which make process groups of their own;
#   2. makes a fresh results folder  $MB/results/<stage>/<timestamp>/  (and points <stage>/latest at it);
#   3. takes the fork's lock  ~/2gbvram/bench.lock  (refuses if another driver holds it for more than 15 s);
#   4. checks the machine is idle (no strata / llama process, 1-minute load under 1.0, waiting up to IDLE_WAIT s);
#   5. checks the clocks: governor "performance" and energy_perf_bias 0 on every CPU;
#   6. checks no Maya process is on the GPU (nvidia-smi), and records the environment in env.txt;
#   7. starts a watchdog that voids the stage on swap activity, MemAvailable < 4 GiB, a clock change or another
#      benchmark process, and stops the stage's whole session.
# At the end: the GPU check again, the clock check again, and STATUS is written:
#   COMPLETE (the stage ran to its end; failed tests are results, not a stage failure), ERROR: <why> (e.g. a build
#   failed), VOID: <why> (an abort condition), REFUSED: <why> (a preflight check failed; nothing was run).
#
# Nothing is written under ~/2gbvram except opening the lock file the fork's drivers already use.

set -u
set -o pipefail

# ---- configuration (override in the environment) ----
DRV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIB="$DRV_DIR/lib"
# the Maya checkout: MAYA_DIR, else the checkout these drivers sit in (bench/2gb/drivers of 2gbVramMaya), else ~/maya
if [ -z "${MAYA_DIR:-}" ] && [ -d "$DRV_DIR/../../../src/qwen4moe" ]; then
    MAYA_DIR="$(cd "$DRV_DIR/../../.." && pwd)"
fi
: "${MAYA_DIR:=$HOME/maya}"
: "${MB:=$HOME/maya-bench}"                    # everything this plan writes
: "${LOCK:=$HOME/2gbvram/bench.lock}"          # the fork's lock (borrowed, never written to)
: "${PY:=$MB/venv/bin/python}"                 # the test venv (lib/venv.sh makes it)
: "${BUILD_JOBS:=10}"                          # compile jobs (10 cores)
: "${CTEST_JOBS:=4}"                           # ctest --parallel, as Maya's CI (tools/qwen4/ci/build_backend.sh)
: "${CTEST_TIMEOUT:=900}"                      # per test, as Maya's CI
: "${IDLE_WAIT:=600}"                          # seconds to wait for the load average to fall under 1.0
: "${MIN_AVAIL_KIB:=4194304}"                  # 4 GiB: below this MemAvailable the stage is void
# Off the ML350 only (to try the drivers on another machine): skips the clock and load checks and marks every
# result NOT VALID. Never set it on the ML350.
: "${MAYA_DRYRUN_OFF_HOST:=0}"
# WAIT_FOR_FREE=1: wait until the server is free instead of refusing: the lock is waited for without a limit, and the
# stage starts once no Strata, llama.cpp or Maya engine process has run and the 1-minute load has stayed under 1.0 for
# FREE_QUIET seconds (checked every minute). The clock check still refuses: the clocks need root.
: "${WAIT_FOR_FREE:=0}"
: "${FREE_QUIET:=600}"
# GPU_EXPECTED=1 (M0): the stage uses the GTX 1050 on purpose; the before/after GPU checks record, never void.
: "${GPU_EXPECTED:=0}"

# The tests get the environment they are started with, as in Maya's CI: no CUDA_VISIBLE_DEVICES or locale is set
# here (one test checks CUDA_VISIBLE_DEVICES is absent). The builds are CPU-only, so no Maya program can use the GPU;
# gpu_check confirms it before and after every stage.

say() { echo "$(date '+%F %T') [$STAGE] $*" | tee -a "$R/log.txt" >&2; }

# ---- 1. own process group ----
own_group() {   # call first, with "$@" of the driver: run in a session of our own (the watchdog stops that session)
    local sid; sid=$(ps -o sid= -p $$ | tr -d ' ')
    if [ "$sid" != "$$" ]; then exec setsid --wait bash "$0" "$@"; fi
}

# ---- 2. results folder ----
new_results() {
    local ts; ts=$(date +%Y%m%d-%H%M%S)
    R="$MB/results/$STAGE/$ts"
    mkdir -p "$R"
    ln -sfn "$ts" "$MB/results/$STAGE/latest"
    : > "$R/log.txt"
    echo "RUNNING" > "$R/STATUS"
}

set_status() { echo "$*" > "$R/STATUS"; say "STATUS: $*"; }

refuse() { set_status "REFUSED: $*"; exit 2; }
fail_stage() { set_status "ERROR: $*"; finish_checks; exit 1; }

# ---- 3. lock ----
take_lock() {
    [ -d "$(dirname "$LOCK")" ] || refuse "the lock's folder $(dirname "$LOCK") does not exist"
    exec 9>>"$LOCK"
    # 15 s of grace: a process of the stage before can hold the lock for a moment after it ends; a driver that is
    # really running holds it far longer, and then this stage refuses
    flock -w 15 9 || refuse "another driver holds $LOCK"
    say "lock $LOCK taken"
}

# ---- 4. idle ----
foreign_procs() {   # benchmark processes that are not ours
    pgrep -a -f 'strata-fourgbvram|strata-server|llama-bench|llama-server|llama-cli|maya-qwen4moe|maya-nemochonk' \
        | grep -v -E "^($$|$BASHPID) " || true
}
wait_until_free() {   # WAIT_FOR_FREE=1: no engine process and load under 1.0, for FREE_QUIET seconds in a row
    local quiet=0 f load t0=$SECONDS
    say "waiting until the server is free: no engine process and load under 1.0 for ${FREE_QUIET}s"
    while [ "$quiet" -lt "$FREE_QUIET" ]; do
        f=$(foreign_procs); load=$(cut -d' ' -f1 /proc/loadavg)
        if [ -z "$f" ] && awk -v l="$load" 'BEGIN{exit !(l < 1.0)}'; then quiet=$((quiet + 60)); else quiet=0; fi
        [ "$quiet" -ge "$FREE_QUIET" ] && break
        sleep 60
    done
    say "the server is free (waited $((SECONDS - t0)) s)"
}
# WAIT_FOR_FREE=1: wait for a quiet server WITHOUT holding the lock (holding it would stop the other drivers from
# starting their next run), then take the lock only if it is free within 15 s and the server is still quiet;
# otherwise let go and wait again.
wait_free_and_lock() {
    [ -d "$(dirname "$LOCK")" ] || refuse "the lock's folder $(dirname "$LOCK") does not exist"
    exec 9>>"$LOCK"
    while :; do
        [ "$MAYA_DRYRUN_OFF_HOST" = 1 ] || wait_until_free
        if flock -w 15 9; then
            if [ -z "$(foreign_procs)" ]; then say "lock $LOCK taken"; return; fi
            flock -u 9
            say "an engine process started while taking the lock: waiting again"
        else
            say "the lock is held by another driver: waiting again"
        fi
        sleep 60
    done
}
check_idle() {
    local f; f=$(foreign_procs)
    [ -z "$f" ] || refuse "other engine or benchmark processes are running: $(echo "$f" | tr '\n' ';')"
    if [ "$MAYA_DRYRUN_OFF_HOST" = 1 ]; then say "dry run off the ML350: load check skipped"; return; fi
    local waited=0 load
    while :; do
        load=$(cut -d' ' -f1 /proc/loadavg)
        awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' && break
        [ "$waited" -ge "$IDLE_WAIT" ] && refuse "1-minute load average $load is not under 1.0 after ${IDLE_WAIT}s"
        sleep 15; waited=$((waited + 15))
    done
    say "idle: load $load"
}

# ---- 5. clocks ----
clock_state() {   # one line: every distinct governor and energy_perf_bias value
    local g e
    g=$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort -u | tr '\n' ',')
    e=$(cat /sys/devices/system/cpu/cpu*/power/energy_perf_bias 2>/dev/null | sort -u | tr '\n' ',')
    echo "governor=${g%,} energy_perf_bias=${e%,}"
}
check_clocks() {
    CLOCKS0=$(clock_state)
    if [ "$MAYA_DRYRUN_OFF_HOST" = 1 ]; then say "dry run off the ML350: clock check skipped ($CLOCKS0)"; return; fi
    [ "$CLOCKS0" = "governor=performance energy_perf_bias=0" ] || refuse "clocks not set ($CLOCKS0). As root: " \
        "echo 0 | tee /sys/devices/system/cpu/cpu*/power/energy_perf_bias; " \
        "echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor (bench/2gb/README.md)"
    say "clocks: $CLOCKS0"
}

# ---- 6. GPU and environment ----
gpu_check() {   # $1 = before|after
    command -v nvidia-smi >/dev/null 2>&1 || { say "nvidia-smi not found: GPU check skipped ($1)"; return 0; }
    local apps; apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)
    echo "$1: ${apps:-none}" >> "$R/gpu.txt"
    if grep -qi maya <<< "$apps"; then
        if [ "$GPU_EXPECTED" = 1 ]; then say "GPU in use by Maya ($1), as this stage expects: $apps"; return 0; fi
        set_status "VOID: a Maya process was on the GPU ($1): $apps"; return 1
    fi
}
record_env() {
    {
        echo "stage: $STAGE"
        echo "started: $(date -Is)"
        echo "host: $(hostname)"
        [ "$MAYA_DRYRUN_OFF_HOST" = 1 ] && echo "DRY RUN OFF THE ML350: NOT VALID"
        echo "maya commit: $(git -C "$MAYA_DIR" rev-parse HEAD 2>/dev/null) ($(cat "$MAYA_DIR/VERSION" 2>/dev/null))"
        echo "maya tree clean: $(git -C "$MAYA_DIR" status --porcelain --untracked-files=no 2>/dev/null | wc -l) modified tracked files"
        echo "drivers: $DRV_DIR"
        echo "clocks: $(clock_state)"
        echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
        echo "cpu flags (avx*): $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^avx' | sort | tr '\n' ' ')"
        echo "memory: $(free -g | awk '/^Mem:/{print $2" GiB total, "$7" GiB available"}')"
        echo "load: $(cat /proc/loadavg)"
        echo "kernel: $(uname -r)"
        echo "os: $(. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME")"
        echo "cmake: $(cmake --version 2>/dev/null | head -1)"
        echo "ninja: $(ninja --version 2>/dev/null)"
        echo "c++: $(c++ --version 2>/dev/null | head -1)"
        echo "python (tests): $("$PY" --version 2>&1)"
        echo "settings: BUILD_JOBS=$BUILD_JOBS CTEST_JOBS=$CTEST_JOBS CTEST_TIMEOUT=$CTEST_TIMEOUT"
        env | grep -E '^(MAYA_|Q4_|CTEST_REGEX|M[0-8]_|KEEP_GOING|WAIT_FOR_FREE|FREE_QUIET|GPU_EXPECTED|CUDA)' | sort | sed 's/^/env: /'
        # git settings from the environment change what some tests see (serve/test_update.py checks remote URLs)
        env | grep -E '^GIT_CONFIG' | sort | sed 's/^/env (git, affects serve\/test_update.py): /'
        echo "user: $(id -un) (uid $(id -u))"
    } > "$R/env.txt"
}

# ---- 7. watchdog ----
not_of_session() {   # not_of_session SID < "PID COMMAND" lines: those of a running process of another session
    local p rest s
    while read -r p rest; do
        s=$(ps -o sid= -p "$p" | tr -d ' ')
        [ -z "$s" ] || [ "$s" = "$1" ] || echo "$p $rest"
    done
}
start_watch() {
    local pg=$$ r="$R" clocks0="$CLOCKS0" min="$MIN_AVAIL_KIB" dry="$MAYA_DRYRUN_OFF_HOST"
    (
        trap - TERM INT
        exec 9>&-   # the watchdog does not hold the lock
        sw0=$(awk '/^pswpin|^pswpout/{s+=$2} END{print s}' /proc/vmstat)
        n=0
        while sleep 1; do
            n=$((n + 1))
            why=""
            sw=$(awk '/^pswpin|^pswpout/{s+=$2} END{print s}' /proc/vmstat)
            [ "$sw" != "$sw0" ] && why="swap activity (pswpin+pswpout $sw0 -> $sw)"
            av=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
            [ -z "$why" ] && [ "$av" -lt "$min" ] && why="MemAvailable ${av} KiB under ${min} KiB"
            if [ -z "$why" ] && [ $((n % 10)) = 0 ]; then
                if [ "$dry" != 1 ]; then
                    c=$(clock_state); [ "$c" != "$clocks0" ] && why="clocks changed: $clocks0 -> $c"
                fi
                # (M8 runs a llama-bench of its own: what the stage started itself is not another's)
                f=$(pgrep -a -f 'strata-fourgbvram|strata-server|llama-bench|llama-server|llama-cli' | not_of_session "$pg")
                [ -n "$f" ] && why="another benchmark process: $(echo "$f" | tr '\n' ';')"
            fi
            [ $((n % 60)) = 0 ] && echo "$(date '+%F %T') $(awk '/^MemAvailable/{print "avail_kib="$2}' /proc/meminfo) swap=$sw load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$r/watch.txt"
            if [ -n "$why" ]; then
                echo "VOID: $why" > "$r/STATUS"
                echo "$(date '+%F %T') watchdog: VOID: $why; stopping session $pg" | tee -a "$r/log.txt" >&2
                pkill -TERM -s "$pg"
                exit 0
            fi
        done
    ) &
    WATCH_PID=$!
}
stop_watch() {
    if [ -n "${WATCH_PID:-}" ]; then kill "$WATCH_PID" 2>/dev/null; wait "$WATCH_PID" 2>/dev/null; fi
    WATCH_PID=""
}

on_term() {
    trap - TERM INT
    grep -q '^VOID' "$R/STATUS" 2>/dev/null || set_status "VOID: stopped by a signal"
    exit 1
}

finish_checks() {   # GPU and clocks after the stage
    stop_watch
    gpu_check after || true
    if [ "$MAYA_DRYRUN_OFF_HOST" != 1 ]; then
        local c; c=$(clock_state)
        if [ "$c" != "$CLOCKS0" ]; then set_status "VOID: clocks changed during the stage: $CLOCKS0 -> $c"; return 1; fi
    fi
    echo "finished: $(date -Is)" >> "$R/env.txt"
}

# llama.cpp's gguf-py, which Maya's Python tools and several tests import (tools/_paths.py): $MAYA_GGUF_PY, or the
# copy Maya's setup puts in third_party/llama.cpp (plan P4). Maya pins llama.cpp 3cf03257 (setup.py), the commit the
# fork's llama.cpp build uses too.
ensure_gguf_py() {
    # MAYA_GGUF_PY, else Maya setup's copy (third_party/llama.cpp), else lib/gguf_py.sh's ($MB/llama.cpp-3cf0325)
    local g="${MAYA_GGUF_PY:-}" c
    if [ -z "$g" ]; then
        for c in "$MAYA_DIR/third_party/llama.cpp/gguf-py" "$MB/llama.cpp-3cf0325/gguf-py"; do
            [ -d "$c/gguf" ] && { g=$c; break; }
        done
    fi
    [ -n "$g" ] && [ -d "$g/gguf" ] || refuse "llama.cpp's gguf-py not found. Run lib/gguf_py.sh once (it fetches it into" \
        "$MB/llama.cpp-3cf0325), or Maya's setup, or set MAYA_GGUF_PY to the gguf-py folder of a llama.cpp 3cf0325 checkout"
    export MAYA_GGUF_PY="$g"
    local c; c=$(git -C "$g/.." rev-parse HEAD 2>/dev/null || echo "not a git checkout")
    echo "gguf-py: $g (llama.cpp commit: $c)" >> "$R/env.txt"
    case "$c" in 3cf03257*) ;; *) say "note: gguf-py's llama.cpp commit is '$c', Maya pins 3cf03257";; esac
}

# The stage's start: every driver calls  stage_begin "$@"  after setting STAGE.
stage_begin() {
    own_group "$@"
    new_results
    trap on_term TERM INT
    [ -d "$MAYA_DIR/.git" ] || refuse "no Maya checkout at $MAYA_DIR (set MAYA_DIR)"
    [ -x "$PY" ] || refuse "no test venv at $PY: run lib/venv.sh first (or set PY)"
    # as your own user, as the fork's drivers: root changes what some tests see (mlock limits, file permissions)
    if [ "$(id -u)" = 0 ] && [ "$MAYA_DRYRUN_OFF_HOST" != 1 ]; then refuse "run as your normal user, not root"; fi
    # everything cheap to check is checked before the wait, which can take hours: gguf-py, the clocks (both again
    # after it), and the stage's own needs (a driver may define stage_preflight before stage_begin)
    if [ "$WAIT_FOR_FREE" = 1 ]; then ensure_gguf_py; check_clocks; fi
    if declare -F stage_preflight >/dev/null; then stage_preflight; fi
    if [ "$WAIT_FOR_FREE" = 1 ]; then wait_free_and_lock; else take_lock; fi
    check_idle
    check_clocks
    gpu_check before || exit 1
    record_env
    ensure_gguf_py
    start_watch
    say "begin (results in $R)"
}

# The stage's end: COMPLETE unless a check failed.
stage_end() {
    finish_checks || exit 1
    if grep -q '^RUNNING' "$R/STATUS"; then
        if [ "${BUILD_FAILURES:-0}" -gt 0 ]; then
            set_status "COMPLETE (build: $BUILD_FAILURES failed objects or targets, see build-failures.txt)"
        else
            set_status "COMPLETE"
        fi
    fi
    [ "$MAYA_DRYRUN_OFF_HOST" = 1 ] && echo "DRY RUN OFF THE ML350: NOT VALID" >> "$R/STATUS"
    say "end"
}

# Run a command with its output in a log, under a time limit; returns the command's exit code (124 = timed out).
run_logged() {   # run_logged LOGFILE SECONDS cmd...
    local log=$1 secs=$2; shift 2
    echo "+ $*" > "$log"
    timeout --kill-after=30 "$secs" "$@" >> "$log" 2>&1
}

# ---- shared steps of the CTest stages ----
need_tools() {
    local t miss=""
    for t in "$@"; do command -v "$t" >/dev/null 2>&1 || miss="$miss $t"; done
    [ -z "$miss" ] || refuse "missing:$miss (Ubuntu: sudo apt-get install -y cmake ninja-build g++ python3-venv)"
}

ensure_tiny_models() {   # plan P7: the tiny Qwen4 models Maya's tests read (bench/qwen4moe in the checkout, as CI)
    # Made again every time (deterministic, seconds) and checked against tests/qwen4moe/tiny_manifest.json.
    # 20 of them (tiny_manifest.json, "quantized") are copies that only llama.cpp's llama-quantize makes. Maya's CI has no llama-quantize and
    # sets Q4_TINY_OPTIONAL=1 (those parts then skip). The manifest's copies match llama-quantize of llama.cpp
    # c1ba741d (the manifest's "specification"); llama.cpp 3cf0325 (the commit setup.py pins, and the fork's build)
    # quantizes 8 of the 20 to different bits (checked on 21 December 2026). So: LLAMA_QUANTIZE=<llama-quantize of
    # c1ba741d> (lib/llama_quantize.sh builds one) makes them all; without it, CI's Q4_TINY_OPTIONAL=1, recorded.
    local lq="${LLAMA_QUANTIZE:-}"
    local q=()
    if [ -n "$lq" ]; then
        [ -x "$lq" ] || fail_stage "LLAMA_QUANTIZE=$lq is not an executable"
        q=(--quantize --llama-quantize "$lq" --threads "$BUILD_JOBS")
        echo "tiny models: with the 20 quantized copies, llama-quantize $lq (sha256 $(sha256sum "$lq" | cut -c1-16))" >> "$R/env.txt"
    else
        export Q4_TINY_OPTIONAL=1
        echo "tiny models: without the 20 quantized copies (LLAMA_QUANTIZE not set): Q4_TINY_OPTIONAL=1, as Maya's CI" >> "$R/env.txt"
        say "LLAMA_QUANTIZE not set: Q4_TINY_OPTIONAL=1 (as Maya's CI); the tests' parts on the quantized tiny copies skip"
    fi
    say "making and checking the tiny Qwen4 models (tools/qwen4/make_tiny_gguf.py ${q[*]})"
    ( cd "$MAYA_DIR" && run_logged "$R/tiny-models.log" 3600 "$PY" tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe \
        --variant all --check tests/qwen4moe/tiny_manifest.json "${q[@]}" )
    local rc=$?
    if [ "$rc" != 0 ]; then
        if [ -n "$lq" ] && grep -q 'DIFFERENT' "$R/tiny-models.log"; then
            fail_stage "the quantized tiny models differ from tests/qwen4moe/tiny_manifest.json (tiny-models.log):" \
                "LLAMA_QUANTIZE must be llama-quantize of llama.cpp c1ba741d (lib/llama_quantize.sh)"
        fi
        fail_stage "tiny models failed (exit code $rc): see tiny-models.log"
    fi
    if [ -z "$lq" ]; then   # a quantized copy left by an earlier run would be read by the tests: keep only this run's
        find "$MAYA_DIR/bench/qwen4moe" -maxdepth 1 \( -name 'q4tiny-wide-*.gguf' -o -name 'q4tiny-conv-*.gguf' \) -delete
    fi
    find "$MAYA_DIR/bench/qwen4moe" -maxdepth 1 -name '*.gguf' | wc -l | sed 's/^/tiny model files: /' >> "$R/env.txt"
}

cmake_configure() {   # cmake_configure SRC BUILD extra-args...
    local src=$1 b=$2; shift 2
    say "configure $src -> $b"
    run_logged "$R/configure.log" 1800 cmake -S "$src" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF -DMAYA_ENABLE_SYCL=OFF \
        -DPython3_EXECUTABLE="$PY" -DMAYA_PYTHON3="$PY" "$@" || fail_stage "configure failed: see configure.log"
}

cmake_build() {   # cmake_build BUILD [targets...]
    # KEEP_GOING=1 (M1): ninja goes on past a target that fails to build; the failed targets are listed in
    # build-failures.txt, the stage goes on, and the tests whose program is missing are recorded as not run.
    local b=$1; shift
    local tg=(); [ $# -gt 0 ] && tg=(--target "$@")
    local kg=(); [ "${KEEP_GOING:-0}" = 1 ] && kg=(-- -k 0)
    say "build $b ${*:-(all)} with $BUILD_JOBS jobs${kg:+ (keep going past failed targets)}"
    local t0=$SECONDS rc
    run_logged "$R/build.log" 14400 cmake --build "$b" --parallel "$BUILD_JOBS" "${tg[@]}" "${kg[@]}"; rc=$?
    echo "build seconds: $((SECONDS - t0)), exit code $rc" >> "$R/env.txt"
    du -sh "$b" 2>/dev/null | sed 's/^/build dir size: /' >> "$R/env.txt"
    if [ "$rc" != 0 ]; then
        grep -E '^FAILED: ' "$R/build.log" | sed 's/^FAILED: //' > "$R/build-failures.txt"
        if [ "${KEEP_GOING:-0}" = 1 ] && [ "$rc" != 124 ]; then
            BUILD_FAILURES=$(wc -l < "$R/build-failures.txt")
            say "build: $BUILD_FAILURES objects or targets failed (build-failures.txt); going on with what was built"
        else
            fail_stage "build failed: see build.log and build-failures.txt"
        fi
    fi
}

# Some test programs are EXCLUDE_FROM_ALL in Maya's CMake (e.g. env_report_test): a plain build skips them, though
# CTest registers them. Build by name every program a registered test runs that the build did not make.
build_test_programs() {   # build_test_programs BUILD
    # The program each test runs, from the CTestTestfile.cmake files (CTest's JSON leaves out the command of a test
    # whose program does not exist): every one under the build tree that is missing is built by its target name.
    local b=$1 missing
    missing=$("$PY" -I - "$b" <<'EOF2'
import os, re, sys
b = os.path.realpath(sys.argv[1]); need = set()
for root, _, files in os.walk(b):
    if "CTestTestfile.cmake" in files:
        text = open(os.path.join(root, "CTestTestfile.cmake"), encoding="utf-8", errors="replace").read()
        for m in re.finditer(r'add_test\(\[=\[[^\]]*\]=\]\s+"([^"]+)"', text):
            exe = m.group(1)
            if os.path.realpath(exe).startswith(b + os.sep) and not os.path.exists(exe):
                need.add(os.path.basename(exe))
print(" ".join(sorted(need)))
EOF2
)
    if [ -z "$missing" ]; then say "every test program is built"; return; fi
    say "building the test programs a plain build skips or failed to build: $missing"
    local rc
    # shellcheck disable=SC2086
    run_logged "$R/build-test-programs.log" 7200 cmake --build "$b" --parallel "$BUILD_JOBS" --target $missing -- -k 0; rc=$?
    if [ "$rc" != 0 ]; then
        grep -E '^FAILED: ' "$R/build-test-programs.log" | sed 's/^FAILED: //' >> "$R/build-failures.txt"
        sort -u -o "$R/build-failures.txt" "$R/build-failures.txt"
        BUILD_FAILURES=$(wc -l < "$R/build-failures.txt")
        say "some of them failed to build (build-failures.txt lists $BUILD_FAILURES objects or targets)"
    fi
}

# ctest, then every failed test again alone; both as JUnit XML, then results.csv.
ctest_run() {   # ctest_run BUILD [extra ctest args...]
    local b=$1; shift
    local sel=(); [ -n "${CTEST_REGEX:-}" ] && sel=(-R "$CTEST_REGEX")
    say "ctest $b ${sel[*]} $* (parallel $CTEST_JOBS, timeout $CTEST_TIMEOUT s)"
    ctest --test-dir "$b" --output-on-failure --timeout "$CTEST_TIMEOUT" --parallel "$CTEST_JOBS" --no-tests=error \
        --output-junit "$R/junit.xml" "${sel[@]}" "$@" > "$R/ctest.log" 2>&1
    local rc=$?
    say "ctest exit code $rc"
    if [ "$rc" != 0 ] && [ -s "$b/Testing/Temporary/LastTestsFailed.log" ]; then
        say "rerun of the failed tests, one at a time"
        ctest --test-dir "$b" --rerun-failed --output-on-failure --timeout "$CTEST_TIMEOUT" --parallel 1 \
            --output-junit "$R/rerun.xml" > "$R/ctest-rerun.log" 2>&1
        say "rerun exit code $?"
    fi
    "$PY" -I "$LIB/collect.py" junit "$R/junit.xml" --rerun "$R/rerun.xml" --stage "$STAGE" --out "$R/results.csv" \
        | tee -a "$R/log.txt"
}
