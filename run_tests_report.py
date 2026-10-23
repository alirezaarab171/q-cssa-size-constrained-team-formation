"""Run the whole test suite and write a per-test PASS / FAIL / ERROR / SKIPPED list from the same run.

  python run_tests_report.py            -> outputs/logs/tests_final.log, outputs/logs/tests_results.csv
Exit code 1 if any test fails or errors.
"""
from __future__ import annotations

import csv
import io
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Recorder(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows = []

    def _add(self, test, status, note=""):
        tid = test.id().split(".")
        self.rows.append({"module": tid[0], "class": tid[1] if len(tid) > 2 else "", "test": tid[-1],
                          "status": status, "note": note})

    def addSuccess(self, test):
        super().addSuccess(test); self._add(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err); self._add(test, "FAIL", str(err[1])[:200])

    def addError(self, test, err):
        super().addError(test, err); self._add(test, "ERROR", str(err[1])[:200])

    def addSkip(self, test, reason):
        super().addSkip(test, reason); self._add(test, "SKIPPED", reason)


def main():
    from common import load_config, out_path
    cfg = load_config()
    logs = out_path(cfg, "logs", "x").parent
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    buf = io.StringIO()
    t0 = time.time()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2, resultclass=Recorder)
    res = runner.run(suite)
    text = buf.getvalue()
    (logs / "tests_final.log").write_text(text, encoding="utf-8")
    with open(logs / "tests_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["module", "class", "test", "status", "note"])
        w.writeheader(); w.writerows(res.rows)
    n = {s: sum(r["status"] == s for r in res.rows) for s in ("PASS", "FAIL", "ERROR", "SKIPPED")}
    print(f"tests: {len(res.rows)} run - PASS {n['PASS']}, FAIL {n['FAIL']}, ERROR {n['ERROR']}, SKIPPED {n['SKIPPED']} "
          f"({time.time() - t0:.0f} s)")
    sys.stdout.write(text[-400:])
    sys.exit(0 if res.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
