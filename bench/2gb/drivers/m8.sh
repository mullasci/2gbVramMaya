#!/bin/bash
# m8.sh - stage M8, off by default: llama.cpp's own speed on this machine, with llama-bench on Qwen4 UD-IQ2_XS, on the
# CPU alone (the card is hidden). It is a reference beside Maya's numbers and no test of Maya: llama-bench cannot run
# Maya's engine. Its result changes only with llama.cpp, the model file or the machine, so once for each is enough.
#
#   ./m8.sh    or    RUN_M8=1 ./run_all.sh    (always the last stage: the others end VOID when they see a llama-bench)
#
#   run:  llama-bench -ngl 0 -t <physical cores> -p 512 -n 64 -r 3 -fa on, after the model file was read into memory
#   out:  llama-bench.json (as it wrote it), llama-bench.log, results.csv (one row for reading, one for writing)
#
# Options (environment): M8_LLAMA_BENCH (default ~/2gbvram/llama.cpp/build-sm61/bin/llama-bench), M8_MODEL (default
#   ~/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf: in one file, with the tensor names llama.cpp reads),
#   M8_THREADS (default: the physical cores), M8_PROMPT, M8_GEN, M8_REPS (512, 64, 3), M8_TIMEOUT (1800 s).
STAGE=M8
. "$(dirname "$0")/lib/common.sh"
: "${M8_LLAMA_BENCH:=$HOME/2gbvram/llama.cpp/build-sm61/bin/llama-bench}"
: "${M8_MODEL:=$HOME/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf}"
: "${M8_THREADS:=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)}"
: "${M8_PROMPT:=512}" "${M8_GEN:=64}" "${M8_REPS:=3}" "${M8_TIMEOUT:=1800}"
stage_preflight() {
    [ -x "$M8_LLAMA_BENCH" ] || refuse "no llama-bench at $M8_LLAMA_BENCH (set M8_LLAMA_BENCH)"
    [ -r "$M8_MODEL" ] || refuse "no model file at $M8_MODEL (set M8_MODEL)"
    local n
    for n in "$M8_THREADS" "$M8_PROMPT" "$M8_GEN" "$M8_REPS" "$M8_TIMEOUT"; do
        [[ "$n" =~ ^[1-9][0-9]*$ ]] || refuse "M8_THREADS, M8_PROMPT, M8_GEN, M8_REPS and M8_TIMEOUT are numbers from 1 on, not '$n'"
    done
}
stage_begin "$@"

d=$(dirname "$(readlink -f "$M8_LLAMA_BENCH")")
{
    echo "llama-bench: $M8_LLAMA_BENCH (llama.cpp commit: $(git -C "$d" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "llama-bench and its libraries, sha256: $(cat "$d"/llama-bench "$d"/lib*.so 2>/dev/null | sha256sum | cut -c1-16)"
    echo "model: $M8_MODEL ($(stat -L -c %s "$M8_MODEL") bytes)"
} >> "$R/env.txt"

t0=$SECONDS
say "reading the model file into memory"
cat "$M8_MODEL" > /dev/null || fail_stage "the model file cannot be read: $M8_MODEL"
say "read in $((SECONDS - t0)) s"

args=(-m "$M8_MODEL" -ngl 0 -t "$M8_THREADS" -p "$M8_PROMPT" -n "$M8_GEN" -r "$M8_REPS" -fa on -o json)
say "llama-bench ${args[*]}"
t0=$SECONDS
echo "+ $M8_LLAMA_BENCH ${args[*]}" > "$R/llama-bench.log"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    timeout --kill-after=30 "$M8_TIMEOUT" "$M8_LLAMA_BENCH" "${args[@]}" > "$R/llama-bench.json" 2>> "$R/llama-bench.log"
rc=$?
say "llama-bench: exit code $rc after $((SECONDS - t0)) s"
[ "$rc" = 0 ] || fail_stage "llama-bench ended with exit code $rc (124: over $M8_TIMEOUT s): see llama-bench.log"
"$PY" -I "$LIB/llama_bench.py" "$R/llama-bench.json" "$M8_PROMPT" "$M8_GEN" "$M8_REPS" --out "$R/results.csv" \
    > "$R/speeds.txt" 2>> "$R/llama-bench.log" || fail_stage "llama-bench's output is not what was asked for: see llama-bench.log"
tee -a "$R/log.txt" < "$R/speeds.txt"
stage_end
