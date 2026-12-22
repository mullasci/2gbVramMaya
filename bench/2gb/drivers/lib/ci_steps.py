#!/usr/bin/env python3
"""lib/ci_steps.py - the "CPU only" steps of Maya's CI, written out as scripts, unchanged.

    ci_steps.py WORKFLOW OUTDIR
writes OUTDIR/NN.sh (each step's `run:` text exactly as in the workflow) and OUTDIR/steps.tsv (NN, job, step name).
GitHub runs a `run:` block with `bash --noprofile --norc -eo pipefail {0}`; m5.sh does the same.
"""
import os
import sys

import yaml


def main():
    wf, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    doc = yaml.safe_load(open(wf, encoding="utf-8"))
    n = 0
    with open(os.path.join(out, "steps.tsv"), "w", encoding="utf-8") as tsv:
        for job, spec in (doc.get("jobs") or {}).items():
            for st in spec.get("steps") or []:
                name = st.get("name") or ""
                if "CPU only)" not in name or "run" not in st:
                    continue
                n += 1
                nn = f"{n:02d}"
                with open(os.path.join(out, nn + ".sh"), "w", encoding="utf-8") as fh:
                    fh.write(st["run"])
                tsv.write(f"{nn}\t{job}\t{name}\n")
    print(f"{n} CPU-only steps written to {out}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
