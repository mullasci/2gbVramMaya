#!/usr/bin/env python3
"""lib/unit_json.py - run unittest tests the way `python -m unittest` does, and write each test's result to JSON.

Two forms, as unittest's own command line:
    unit_json.py --json OUT discover -s START -p PATTERN [-t TOP]
    unit_json.py --json OUT NAME [NAME ...]          (module or test names, e.g. serve.test_qwen4moe_cli)

The text output is unittest's own (verbosity 2, on stderr). The JSON is a list of
    {"id", "result": passed|failed|error|skipped|expected_failure|unexpected_success, "seconds", "detail"}.
A subtest that fails makes its test "failed" (or "error"), with the subtest named in "detail".
Exit code: 0 when everything passed or skipped, or when no test ran (Maya's CI counts "NO TESTS RAN" as ok);
1 otherwise. A module that cannot be imported is an "error" row with unittest's loader message.
"""
import json
import os
import sys
import time
import traceback
import unittest


def main(argv):
    if len(argv) < 3 or argv[0] != "--json":
        sys.stderr.write(__doc__)
        return 2
    out, rest = argv[1], argv[2:]
    # as `python -m unittest`: the current directory first on the path, not this file's directory
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    sys.path.insert(0, os.getcwd())

    loader = unittest.TestLoader()
    if rest[0] == "discover":
        opts = {"-s": ".", "-p": "test*.py", "-t": None}
        i = 1
        while i < len(rest):
            opts[rest[i]] = rest[i + 1]
            i += 2
        suite = loader.discover(opts["-s"], pattern=opts["-p"], top_level_dir=opts["-t"])
    else:
        suite = loader.loadTestsFromNames(rest)

    rows = {}
    order = []

    def row(test):
        tid = test.id()
        if tid not in rows:
            rows[tid] = {"id": tid, "result": "passed", "seconds": 0.0, "detail": ""}
            order.append(tid)
        return rows[tid]

    def last_line(err):
        text = "".join(traceback.format_exception(*err)).strip().splitlines()
        return text[-1][:500] if text else ""

    class Result(unittest.TextTestResult):
        def startTest(self, test):
            self._t0 = time.monotonic()
            row(test)
            super().startTest(test)

        def stopTest(self, test):
            row(test)["seconds"] = round(time.monotonic() - getattr(self, "_t0", time.monotonic()), 3)
            super().stopTest(test)

        def addError(self, test, err):
            r = row(test); r["result"] = "error"; r["detail"] = last_line(err)
            super().addError(test, err)

        def addFailure(self, test, err):
            r = row(test); r["result"] = "failed"; r["detail"] = last_line(err)
            super().addFailure(test, err)

        def addSkip(self, test, reason):
            r = row(test); r["result"] = "skipped"; r["detail"] = str(reason)[:500]
            super().addSkip(test, reason)

        def addExpectedFailure(self, test, err):
            row(test)["result"] = "expected_failure"
            super().addExpectedFailure(test, err)

        def addUnexpectedSuccess(self, test):
            row(test)["result"] = "unexpected_success"
            super().addUnexpectedSuccess(test)

        def addSubTest(self, test, subtest, err):
            if err is not None:
                r = row(test)
                failed = issubclass(err[0], test.failureException)
                if r["result"] not in ("error",):
                    r["result"] = "failed" if failed else "error"
                r["detail"] = (f"{subtest._subDescription()}: {last_line(err)}")[:500]
            super().addSubTest(test, subtest, err)

    runner = unittest.TextTestRunner(verbosity=2, resultclass=Result, stream=sys.stderr)
    res = runner.run(suite)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump([rows[t] for t in order], fh, indent=0)
    if res.testsRun == 0:
        sys.stderr.write("NO TESTS RAN\n")
        return 0
    bad = any(rows[t]["result"] in ("failed", "error", "unexpected_success") for t in order)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
