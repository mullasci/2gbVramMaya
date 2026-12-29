#!/bin/bash
# lib/summary.sh - the latest run of each stage: its STATUS and its test totals, from results.csv.
: "${MB:=$HOME/maya-bench}"
for s in M1 M2 M3 M4 M5 M6 M7 M8; do
    d="$MB/results/$s/latest"
    [ -d "$d" ] || [ "$s" != M8 ] || continue   # off by default: not missed when it never ran
    [ -d "$d" ] || { printf '%-3s not run\n' "$s"; continue; }
    st=$(head -1 "$d/STATUS")
    tot=""
    if [ -f "$d/results.csv" ]; then
        tot=$(python3 -I - "$d/results.csv" <<'EOF'
import csv, sys
from collections import Counter
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
c = Counter(r["result"] for r in rows)
fl = sum(1 for r in rows if r.get("rerun") == "passed")
print(f"{len(rows)} tests: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + (f"; {fl} passed on rerun" if fl else ""))
EOF
)
    fi
    printf '%-3s %-40s %s  (%s)\n' "$s" "$st" "$tot" "$(readlink -f "$d")"
    if [ "$s" = M8 ] && [ -f "$d/speeds.txt" ]; then sed 's/^/    /' "$d/speeds.txt"; fi
done
