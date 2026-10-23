"""Write a SYNTHETIC demo questionnaire file with exactly the format of the restricted study data.

The real questionnaire data are not public (confidential interpersonal ratings; access on request, see
README.md). To let anyone run the complete pipeline and the tests from a clean folder, this script writes a
synthetic file with the same structure:
  columns  id, name, prof1 ... prof27, type
  rows     20 respondents x 2 layers (type = scientific / non_scientific), 7 non-respondents without rows
  values   own column 0 (self-rating not collected), all other cells integers 1-5
The ratings are drawn from a simple latent-group model with a fixed seed. They are NOT the study data and
none of the numbers in the manuscript can be obtained from them.

  python make_synthetic_data.py --out data/SYNTHETIC_demo_questionnaire.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261022


def synthetic(seed=SEED, n_people=27, n_resp=20):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 3, n_people)                 # latent working groups
    activity = rng.normal(0, 0.6, n_people)               # how strongly a person rates in general
    popularity = rng.normal(0, 0.5, n_people)             # how strongly a person is rated
    respondents = np.arange(n_resp)                       # synthetic respondents: prof1 ... prof20
    rows = []
    rid = 1
    for i in respondents:
        base_sci = 1.2 + 1.6 * (group == group[i]) + activity[i] + popularity + rng.normal(0, 0.8, n_people)
        base_soc = 0.6 * base_sci + 0.9 + rng.normal(0, 0.8, n_people)
        if i in (3, 11):                                  # two near-constant raters (exercise the sensitivity code)
            base_sci = base_sci - 3.0
            base_soc = base_soc - 3.0
        for layer, base in [("scientific", base_sci), ("non_scientific", base_soc)]:
            r = np.clip(np.rint(base), 1, 5).astype(int)
            r[i] = 0
            rows.append([rid, f"prof{i + 1}"] + r.tolist() + [layer])
            rid += 1
    cols = ["id", "name"] + [f"prof{j}" for j in range(1, n_people + 1)] + ["type"]
    return pd.DataFrame(rows, columns=cols)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "SYNTHETIC_demo_questionnaire.csv"))
    a = ap.parse_args()
    df = synthetic()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print("synthetic demo data written:", a.out, df.shape)


if __name__ == "__main__":
    main()
