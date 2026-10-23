"""Compare results recomputed in a clean folder with the results used in the manuscript.

  python compare_reproduction.py --new <clean folder>/outputs_quick --ref outputs

Compares every column except run times of the files that the quick chain recomputes completely
(data audit, layer statistics and network inference, exact optima, penalty validation, stability, sensitivity
networks, classical heuristics). QAOA is not compared because the quick chain uses a tiny budget.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ["results/exact_results.csv", "results/penalty_validation.csv", "results/perturbation_stability.csv",
         "results/perturbation_replicates.csv", "results/sensitivity_networks.csv", "results/classical_summary.csv",
         "results/pareto_fronts.csv", "tables/layer_comparison.csv", "tables/layer_cross_statistics.json",
         "tables/layer_inference.json", "tables/lambda_bounds.csv", "tables/k_analysis.csv", "tables/combined_tradeoff.csv"]


def cmp_csv(a, b):
    A, B = pd.read_csv(a), pd.read_csv(b)
    cols = [c for c in A.columns if "runtime" not in c and c in B.columns]
    if len(A) != len(B):
        return False, f"rows {len(A)} vs {len(B)}"
    bad = []
    for c in cols:
        x, y = A[c], B[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.astype(float), y.astype(float), atol=1e-9, equal_nan=True):
                bad.append(c)
        elif not (x.fillna("<NA>").astype(str) == y.fillna("<NA>").astype(str)).all():   # NaN == NaN for text
            bad.append(c)
    return not bad, ("identical" if not bad else f"differs in {bad}")


def cmp_json(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    return A == B, "identical" if A == B else "differs"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    rows, ok_all = [], True
    for f in FILES:
        pa, pb = Path(a.new) / f, Path(a.ref) / f
        if not pa.exists() or not pb.exists():
            rows.append({"file": f, "status": "MISSING", "detail": f"new={pa.exists()} ref={pb.exists()}"}); ok_all = False
            continue
        ok, det = (cmp_json if f.endswith(".json") else cmp_csv)(pa, pb)
        rows.append({"file": f, "status": "IDENTICAL" if ok else "DIFFERENT", "detail": det}); ok_all &= ok
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("ALL IDENTICAL" if ok_all else "SOME FILES DIFFER")
    if a.report:
        df.to_csv(a.report, index=False)


if __name__ == "__main__":
    main()
