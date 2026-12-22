#!/usr/bin/env python3
"""lib/collect.py - one results.csv per stage, one row per test, from what the stage wrote.

    collect.py junit  JUNIT.xml [--rerun RERUN.xml] --stage S --out results.csv     (CTest's JUnit output)
    collect.py json   DIR [--rerun DIR2] --stage S --out results.csv                (lib/unit_json.py files, *.json)
    collect.py steps  STEPS.tsv --stage S --out results.csv                         (m5/m6: NN<TAB>name<TAB>rc<TAB>seconds<TAB>log)
    collect.py merge  A.csv B.csv ... --out results.csv                             (several parts of one stage)

Columns: stage, id, result (passed, failed, error, skipped, timeout, expected_failure, unexpected_success, not_run:
the test's program was not built),
seconds, detail (the skip reason, or the last line of the failure), rerun (the result of the one rerun, alone, of a
failed test; empty when it was not rerun), source. Prints the totals.
"""
import argparse
import csv
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter

COLS = ["stage", "id", "result", "seconds", "detail", "rerun", "source"]


def tail(text, n=1):
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    return " | ".join(lines[-n:])[:500]


def junit_rows(path):
    rows = {}
    if not path or not os.path.exists(path):
        return rows
    for tc in ET.parse(path).getroot().iter("testcase"):
        name = tc.get("name")
        out = (tc.findtext("system-out") or "")
        fail, skip = tc.find("failure"), tc.find("skipped")
        status = (tc.get("status") or "").lower()
        if fail is not None:
            msg = fail.get("message") or ""
            res = "timeout" if "timeout" in msg.lower() or "timeout" in out[-300:].lower() else "failed"
            det = (msg + ": " if msg else "") + tail(out)
        elif skip is not None or status in ("notrun", "disabled"):
            msg = (skip.get("message") if skip is not None else status) or ""
            # CTest's "Unable to find executable": the test's program was not built (M1 keeps going past build
            # failures); not a test that chose to skip
            res = "not_run" if "unable to find executable" in msg.lower() else "skipped"
            det = msg + ": " + tail(out)
        else:
            res, det = "passed", ""
        rows[name] = {"id": name, "result": res, "seconds": tc.get("time") or "", "detail": det[:500]}
    return rows


def json_rows(d):
    rows = {}
    if not d or not os.path.isdir(d):
        return rows
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            data = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError) as e:
            rows[os.path.basename(f)] = {"id": os.path.basename(f), "result": "error", "seconds": "",
                                         "detail": f"unreadable result file: {e}"}
            continue
        for r in data:
            rows[r["id"]] = {"id": r["id"], "result": r["result"], "seconds": r.get("seconds", ""),
                             "detail": r.get("detail", "")}
    # modules that wrote no JSON (timed out, crashed before the end): one row from modules.csv
    mc = os.path.join(d, "modules.csv")
    if os.path.exists(mc):
        for m in csv.DictReader(open(mc)):
            if not os.path.exists(os.path.join(d, m["module"] + ".json")):
                rows[m["module"]] = {"id": m["module"] + " (whole module)",
                                     "result": {"124": "timeout", "77": "skipped"}.get(m["rc"], "error"),
                                     "seconds": m["seconds"], "detail": f"no per-test results; see {m['module']}.log"}
    return rows


def write(rows, rerun, stage, source, out):
    bad = {"failed", "error", "timeout", "unexpected_success"}
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for k, r in rows.items():
            rr = rerun.get(k, {}).get("result", "") if r["result"] in bad else ""
            w.writerow({"stage": stage, "id": r["id"], "result": r["result"], "seconds": r["seconds"],
                        "detail": r["detail"], "rerun": rr, "source": source})
    totals(out)


def totals(out):
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    c = Counter(r["result"] for r in rows)
    flaky = sum(1 for r in rows if r["rerun"] == "passed")
    print(f"{out}: {len(rows)} tests: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
          + (f"; {flaky} failed then passed when rerun alone" if flaky else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["junit", "json", "steps", "merge"])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--rerun")
    ap.add_argument("--stage", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "junit":
        write(junit_rows(a.inputs[0]), junit_rows(a.rerun), a.stage, "ctest", a.out)
    elif a.mode == "json":
        write(json_rows(a.inputs[0]), json_rows(a.rerun), a.stage, "unittest", a.out)
    elif a.mode == "steps":
        rows = {}
        for line in open(a.inputs[0], encoding="utf-8"):
            nn, name, rc, secs, log = line.rstrip("\n").split("\t")
            res = "passed" if rc == "0" else ("timeout" if rc == "124" else ("skipped" if rc == "77" else "failed"))
            det = "" if rc == "0" else f"exit code {rc}: " + (tail(open(log, errors="replace").read(), 2) if os.path.exists(log) else "")
            rows[nn] = {"id": name, "result": res, "seconds": secs, "detail": det}
        write(rows, {}, a.stage, "script", a.out)
    else:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            for f in a.inputs:
                if os.path.exists(f):
                    for r in csv.DictReader(open(f, encoding="utf-8")):
                        w.writerow(r)
        totals(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
