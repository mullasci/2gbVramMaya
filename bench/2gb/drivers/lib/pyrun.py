#!/usr/bin/env python3
"""lib/pyrun.py - Maya's CI runner for its Python tests (the `run_parallel_tests.py` written by
.github/workflows/tests.yml), with each test's result kept.

Same as CI: one module at a time per worker (`unittest discover -s SUITE -p <file>` [-t TOP]), WORKERS workers,
each module with its own TMPDIR, TEMP, TMP and HOME (a fresh temporary folder), 600 s per module, and "NO TESTS RAN"
counted as ok. Different from CI: the run goes through lib/unit_json.py, so every test's result is written to
OUT/<module>.json; each module's output is kept in OUT/<module>.log; OUT/modules.csv has one row per module.

    pyrun.py --py PY --suite serve --workers 4 --top . --out DIR [--pattern 'test_*.py'] [--only a.py,b.py]
Exit code 1 if any module failed (rc != 0), else 0.
"""
import argparse
import concurrent.futures
import csv
import glob
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top")
    ap.add_argument("--pattern", default="test_*.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--only", help="comma-separated file names to run (a rerun)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.suite, a.pattern)))
    if a.only:
        keep = set(a.only.split(","))
        files = [f for f in files if os.path.basename(f) in keep]
    if not files:
        print(f"no tests found in {a.suite}", file=sys.stderr)
        return 1

    def run_one(path):
        fname = os.path.basename(path)
        label = os.path.splitext(path)[0].replace(os.sep, ".")
        js = os.path.join(a.out, label + ".json")
        cmd = [a.py, "-X", "faulthandler", os.path.join(HERE, "unit_json.py"), "--json", js,
               "discover", "-s", a.suite, "-p", fname]
        if a.top:
            cmd += ["-t", a.top]
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="maya-test-") as td:
            env = dict(os.environ, TMPDIR=td, TEMP=td, TMP=td, HOME=td)
            try:
                r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
                rc, out, err = r.returncode, r.stdout, r.stderr
            except subprocess.TimeoutExpired as e:
                rc = 124
                out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
                err = (e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")) \
                    + f"\nTIMEOUT after {a.timeout}s\n"
        dt = time.monotonic() - t0
        with open(os.path.join(a.out, label + ".log"), "w", encoding="utf-8") as fh:
            fh.write("+ " + " ".join(cmd) + "\n" + out + "\n--- stderr ---\n" + err)
        return label, fname, rc, dt

    t_all = time.monotonic()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for label, fname, rc, dt in ex.map(run_one, files):
            status = "ok" if rc == 0 else ("TIMEOUT" if rc == 124 else f"FAIL (rc={rc})")
            print(f"{label:55s} {status:14s} {dt:7.1f}s", flush=True)
            rows.append({"module": label, "file": fname, "rc": rc, "seconds": round(dt, 1), "status": status})
    with open(os.path.join(a.out, "modules.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["module", "file", "rc", "seconds", "status"])
        w.writeheader()
        w.writerows(rows)
    failed = [r for r in rows if r["rc"] != 0]
    print(f"\n{a.suite}: {len(rows)} modules, {len(failed)} failed in {time.monotonic() - t_all:.1f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
