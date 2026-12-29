#!/bin/bash
# run_all.sh - stages M1 to M7 in order (test plan, section 7b), each with its own preflight checks, lock and
# watchdog. Failed tests do not stop the run: they are results. A stage that ends VOID, ERROR or REFUSED stops it,
# and the stages after it are not started.
#   run_all.sh            M1 .. M7
#   run_all.sh M3 M5      only those, in that order
#   RUN_M8=1 run_all.sh   M8 after them: llama.cpp's own speed with llama-bench, as a reference (off by default)
# Then lib/summary.sh prints the totals of the latest run of every stage.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
: "${MB:=$HOME/maya-bench}"
stages=("$@"); [ ${#stages[@]} -gt 0 ] || { stages=(M1 M2 M3 M4 M5 M6 M7); [ "${RUN_M8:-0}" = 1 ] && stages+=(M8); }
for s in "${stages[@]}"; do
    n=$(echo "$s" | tr 'M' 'm')
    [ -x "$D/$n.sh" ] || { echo "no driver $D/$n.sh" >&2; exit 2; }
    echo "=== $s: $(date '+%F %T')"
    bash "$D/$n.sh"
    rc=$?
    st=$(head -1 "$MB/results/$s/latest/STATUS" 2>/dev/null)
    echo "=== $s: exit code $rc, $st"
    case "$st" in COMPLETE*) ;; *) echo "stopping: $s did not complete" >&2; exit 1;; esac
done
bash "$D/lib/summary.sh"
