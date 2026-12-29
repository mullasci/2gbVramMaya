#!/usr/bin/env python3
"""Stage M8: llama-bench's JSON as results.csv, one row for reading a prompt and one for writing; prints the speeds.

    llama_bench.py llama-bench.json PROMPT GEN REPS --out results.csv

Ends with an error unless both tests are there once, each with REPS repetitions and a speed above 0."""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect import COLS  # noqa: E402


def rows(tests: list, prompt: int, gen: int, reps: int) -> list:
    out = []
    for what, key in (("reads a prompt of %d tokens" % prompt, (prompt, 0)), ("writes %d tokens" % gen, (0, gen))):
        found = [t for t in tests if (t["n_prompt"], t["n_gen"]) == key]
        if len(found) != 1:
            raise ValueError(f"{len(found)} results for '{what}', not 1")
        t = found[0]
        speeds = t["samples_ts"]
        if len(speeds) != reps or min(speeds) <= 0:
            raise ValueError(f"'{what}': the speeds {speeds}, not {reps} above 0")
        out.append({"stage": "M8", "id": f"llama-bench {what}", "result": "passed",
                    "seconds": f"{sum(t['samples_ns']) / 1e9:.1f}",
                    "detail": f"{t['avg_ts']:.2f} tok/s, {min(speeds):.2f} to {max(speeds):.2f} in {reps} repetitions, "
                              f"{t['n_threads']} threads", "rerun": "", "source": "llama-bench.json"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("prompt", type=int)
    ap.add_argument("gen", type=int)
    ap.add_argument("reps", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        with open(a.json, encoding="utf-8") as fh:
            table = rows(json.load(fh), a.prompt, a.gen, a.reps)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"llama_bench.py: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"{r['id']}: {r['detail']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
