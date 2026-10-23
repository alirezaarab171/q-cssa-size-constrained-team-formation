"""Run the whole pipeline (or selected steps) in order. Works from any current directory.

  python run_all.py                      # everything (the QAOA part takes several hours on 2 CPU cores)
  python run_all.py --steps audit networks qubo exact classical
  python run_all.py --quick              # QAOA only for K=5 with 2 starts (smoke test of the full chain)
  python run_all.py --data path/to/h321842_questionnaire_db.csv --out path/to/outputs
In the public package config.yaml points to the SYNTHETIC demo data and writes to outputs_demo/.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from common import base_parser, env_info, load_config, out_path, write_json

ROOT = Path(__file__).resolve().parent
STEPS = ["smoke", "audit", "networks", "qubo", "exact", "classical", "qaoa", "summary", "recompute", "circuits",
         "validate", "figures", "paperfigs", "report", "tests"]


def run(cmd, logf):
    t0 = time.time()
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    with open(logf, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  rc={r.returncode}  {' '.join(str(c) for c in cmd)}\n")
    if r.returncode != 0:
        raise SystemExit(f"step failed: {' '.join(str(c) for c in cmd)}")


def main():
    p = base_parser(__doc__)
    p.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    cfg = load_config(args)
    py = sys.executable
    S = lambda name: ROOT / name
    common = ["--config", args.config] + (["--data", args.data] if args.data else []) + (["--out", args.out] if args.out else [])
    logf = out_path(cfg, "logs", "run_all.log")
    write_json(out_path(cfg, "logs", "environment.json"), env_info())
    quick = ["--K", "5", "--starts", "2", "--maxiter", "30"] if args.quick else []
    for s in args.steps:
        if s == "smoke":
            run([py, S("qiskit_smoke_test.py")], logf)
        elif s == "audit":
            run([py, S("data_audit.py")] + common, logf)
        elif s == "networks":
            run([py, S("build_networks.py")] + common, logf)
        elif s == "qubo":
            run([py, S("build_qubo.py")] + common, logf)
        elif s == "exact":
            run([py, S("solve_exact.py")] + common, logf)
        elif s == "classical":
            run([py, S("classical_baselines.py")] + common, logf)
        elif s == "qaoa":
            q = [py, S("run_qaoa.py")]
            run(q + ["--scenarios", "sci", "soc", "--mixers", "x", "xy_ring", "--tag", "main"] + quick + common, logf)
            run(q + ["--scenarios", "sci", "soc", "--mixers", "x", "--lambda-spec", "10K+1", "--budget", "sensitivity",
                     "--tag", "lam"] + quick + common, logf)
            run(q + ["--scenarios", "comb_a0.50", "--mixers", "x", "xy_ring", "--budget", "sensitivity", "--tag", "comb"]
                + quick + common, logf)
            if not args.quick:
                run(q + ["--scenarios", "sci", "--K", "5", "--mixers", "x", "--starts", "4", "--maxiter", "800",
                         "--tag", "pilot800"] + common, logf)
        elif s == "circuits":
            run([py, S("make_circuits.py")] + common, logf)
        elif s == "validate":
            run([py, S("validate_circuits.py")] + common, logf)
        elif s == "summary":
            run([py, S("summarise_results.py")] + common, logf)
        elif s == "recompute":
            # re-derive every QAOA metric from the stored angles and seeds, then build the QAOA tables
            run([py, S("recompute_qaoa_metrics.py")] + common, logf)
            run([py, S("qaoa_tables.py")] + common, logf)
        elif s == "figures":
            run([py, S("plot_results.py")] + common, logf)
        elif s == "paperfigs":
            run([py, S("make_paper_circuit_figures.py")] + common, logf)
        elif s == "report":
            run([py, S("interpretation_report.py")] + common, logf)
        elif s == "tests":
            run([py, S("run_tests_report.py")], logf)


if __name__ == "__main__":
    main()
