#!/bin/bash
# m5.sh - stage M5: the "CPU only" steps of Maya's CI (.github/workflows/tests.yml, 25 at v1.2.35). Each step
# compiles its own test with the system c++ (-Werror, as written) and runs it.
#
#   lib/ci_steps.py writes each step's `run:` text, unchanged, to steps/NN.sh; each runs as GitHub runs it
#   (bash --noprofile --norc -eo pipefail), from the Maya checkout, with RUNNER_TEMP set to a folder of its own,
#   15 minutes at most. A step that fails runs once more, alone (they run one at a time already: the rerun tells
#   a flaky test from a steady failure).
# Results: steps/ (the scripts), NN.log, NN-rerun.log, steps.tsv, results.csv.
STAGE=M5
. "$(dirname "$0")/lib/common.sh"
stage_begin "$@"
need_tools c++

S="$R/steps"
"$PY" "$LIB/ci_steps.py" "$MAYA_DIR/.github/workflows/tests.yml" "$S" | tee -a "$R/log.txt" \
    || fail_stage "no CPU-only steps found in tests.yml"
: > "$R/steps.tsv"; : > "$R/rerun.tsv"
while IFS=$'\t' read -r nn _job name; do
    tmp="$MB/ci-tmp/$nn"; rm -rf "$tmp"; mkdir -p "$tmp"
    t0=$SECONDS
    ( cd "$MAYA_DIR" && RUNNER_TEMP="$tmp" run_logged "$R/$nn.log" 900 bash --noprofile --norc -eo pipefail "$S/$nn.sh" )
    rc=$?
    say "$nn $name: exit code $rc"
    printf '%s\t%s\t%s\t%s\t%s\n' "$nn" "$name" "$rc" "$((SECONDS - t0))" "$R/$nn.log" >> "$R/steps.tsv"
    if [ "$rc" != 0 ]; then
        rm -rf "$tmp"; mkdir -p "$tmp"
        ( cd "$MAYA_DIR" && RUNNER_TEMP="$tmp" run_logged "$R/$nn-rerun.log" 900 bash --noprofile --norc -eo pipefail "$S/$nn.sh" )
        rr=$?
        say "$nn rerun: exit code $rr"
        printf '%s\t%s\n' "$name" "$rr" >> "$R/rerun.tsv"
    fi
done < "$S/steps.tsv"
"$PY" -I "$LIB/collect.py" steps "$R/steps.tsv" --stage M5 --out "$R/results.csv" | tee -a "$R/log.txt"
# the reruns, into the rerun column
"$PY" -I - "$R/results.csv" "$R/rerun.tsv" <<'EOF'
import csv, sys
res, rr = sys.argv[1], sys.argv[2]
re = {}
for line in open(rr, encoding="utf-8"):
    name, rc = line.rstrip("\n").split("\t")
    re[name] = "passed" if rc == "0" else ("timeout" if rc == "124" else "failed")
rows = list(csv.DictReader(open(res, encoding="utf-8")))
for r in rows:
    if r["id"] in re:
        r["rerun"] = re[r["id"]]
with open(res, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["stage"])
    w.writeheader(); w.writerows(rows)
EOF
stage_end
