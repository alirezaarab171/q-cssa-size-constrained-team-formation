"""Step 1 - audit the raw questionnaire CSV without modifying it.

Checks: structure, rater/target convention, respondents and non-respondents,
diagonal, missingness, value range, duplicates, completeness of the induced
respondent sub-network, low-variance raters. Writes
outputs/audit/audit_report.md and outputs/audit/audit_summary.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import base_parser, env_info, load_config, log, out_path, rel, write_json


def audit(cfg: dict) -> dict:
    raw = pd.read_csv(cfg["data_path"])
    n_t = cfg["n_targets"]
    cols = [f"prof{i}" for i in range(1, n_t + 1)]
    res: dict = {"file": rel(cfg["data_path"]), "shape": list(raw.shape), "columns": list(raw.columns)}

    problems = []
    if list(raw.columns[:2]) != ["id", "name"] or raw.columns[-1] != "type":
        problems.append("unexpected column layout")
    if list(raw.columns[2:2 + n_t]) != cols:
        problems.append("target columns are not prof1..profN in order")
    res["type_counts"] = raw["type"].value_counts().to_dict()
    res["duplicate_name_type_rows"] = int(raw.duplicated(["name", "type"]).sum())
    res["duplicate_ids"] = int(raw["id"].duplicated().sum())
    res["id_values"] = raw["id"].tolist()
    ids = raw["id"].tolist()
    res["id_gaps"] = [i for i in range(min(ids), max(ids) + 1) if i not in ids]
    res["nan_cells"] = int(raw[cols].isna().sum().sum())

    respondents = sorted(raw["name"].unique(), key=lambda s: int(s[4:]))
    nonresp = [c for c in cols if c not in respondents]
    res["n_people"] = n_t
    res["respondents"] = respondents
    res["n_respondents"] = len(respondents)
    res["non_respondents"] = nonresp
    res["each_respondent_has_both_layers"] = bool(
        all(set(raw.loc[raw.name == r, "type"]) == set(cfg["layers"].values()) for r in respondents))
    res["rater_target_rule"] = ("row = rater (column `name`), column profJ = rated target J; "
                                "confirmed because the cell [name=profI, column profI] is always 0 "
                                "(self-rating not collected) and every other cell is in 1..5")

    layers = {}
    for short, label in cfg["layers"].items():
        d = raw[raw["type"] == label].set_index("name").loc[respondents, cols]
        diag = [int(d.loc[r, r]) for r in respondents]
        mask = np.ones(d.shape, bool)
        for i, r in enumerate(respondents):
            mask[i, cols.index(r)] = False
        off = d.values[mask]
        sub = d[respondents].values.astype(float)
        m = ~np.eye(len(respondents), dtype=bool)
        vals, cnts = np.unique(off, return_counts=True)
        low_var = []
        nc = cfg.get("near_constant", {})
        thr = sorted(nc.get("share_lowest_thresholds", [0.88]))
        for r in respondents:
            row = d.loc[r, [c for c in cols if c != r]].values.astype(float)          # 26 rated colleagues
            row19 = d.loc[r, [c for c in respondents if c != r]].values.astype(float)  # 19 respondents
            share26 = float((row == cfg["rating_min"]).mean())
            if share26 >= thr[0] or row.std() < 0.5:
                low_var.append({"rater": r, "share_of_1_over_26": round(share26, 3),
                                "share_of_1_over_19": round(float((row19 == cfg["rating_min"]).mean()), 3),
                                "sd_over_26": round(float(row.std()), 3), "mean_over_26": round(float(row.mean()), 3),
                                "flagged_at": [t for t in thr if share26 >= t]})
        layers[short] = {
            "label_in_csv": label,
            "diagonal_values": sorted(set(diag)),
            "observed_offdiag_ratings_all_targets": int(off.size),
            "missing_outgoing_ratings_from_non_respondents": int(len(nonresp) * (n_t - 1)),
            "zeros_off_diagonal": int((off == 0).sum()),
            "min": int(off.min()), "max": int(off.max()),
            "value_counts": {int(v): int(c) for v, c in zip(vals, cnts)},
            "respondent_subnetwork_offdiag_cells": int(m.sum()),
            "respondent_subnetwork_missing": int(np.isnan(sub[m]).sum()),
            "respondent_subnetwork_mean": round(float(sub[m].mean()), 4),
            "respondent_subnetwork_sd": round(float(sub[m].std(ddof=1)), 4),
            "near_constant_raters": low_var,
            "share_by_rating_over_520_all_targets": {int(v): round(float((off == v).mean()), 4) for v in range(1, 6)},
            "share_by_rating_over_380_respondent_subnetwork": {int(v): round(float((sub[m] == v).mean()), 4) for v in range(1, 6)},
            "mean_over_520": round(float(off.mean()), 4), "mean_over_380": round(float(sub[m].mean()), 4),
        }
        if off.min() < cfg["rating_min"] or off.max() > cfg["rating_max"]:
            problems.append(f"{short}: rating outside {cfg['rating_min']}..{cfg['rating_max']}")
        if set(diag) != {0}:
            problems.append(f"{short}: diagonal not all zero")
    res["layers"] = layers
    res["problems"] = problems
    res["complete_respondent_subnetwork"] = all(
        layers[l]["respondent_subnetwork_missing"] == 0 and layers[l]["zeros_off_diagonal"] == 0 for l in layers)
    res["environment"] = env_info()
    return res


def write_report(cfg, res):
    L = []
    L.append("# Data audit report\n")
    L.append(f"File: `{res['file']}`  shape = {res['shape'][0]} rows x {res['shape'][1]} columns\n")
    L.append("## Structure")
    L.append(f"- Columns: `id`, `name`, `prof1..prof{cfg['n_targets']}`, `type`.")
    L.append(f"- `type` counts: {res['type_counts']}")
    L.append(f"- Duplicate (name,type) rows: {res['duplicate_name_type_rows']}; duplicate ids: {res['duplicate_ids']}; "
             f"NaN cells: {res['nan_cells']}")
    L.append(f"- `id` is a row counter with gaps {res['id_gaps']} (not used in the analysis).")
    L.append(f"- Rater/target rule: {res['rater_target_rule']}.")
    L.append("\n## People")
    L.append(f"- People in the roster: {res['n_people']}; respondents: {res['n_respondents']}; "
             f"non-respondents: {len(res['non_respondents'])}")
    L.append(f"- Respondents: {', '.join(res['respondents'])}")
    L.append(f"- Non-respondents (no outgoing ratings recorded): {', '.join(res['non_respondents'])}")
    L.append(f"- Every respondent has both layers: {res['each_respondent_has_both_layers']}")
    L.append("\n## Layers")
    for short, d in res["layers"].items():
        L.append(f"### {short} (`type == {d['label_in_csv']}`)")
        L.append(f"- Diagonal values: {d['diagonal_values']} (0 = self-rating not collected, NOT missing data)")
        L.append(f"- Observed off-diagonal ratings (20 raters x 26 targets): {d['observed_offdiag_ratings_all_targets']}; "
                 f"zeros off-diagonal: {d['zeros_off_diagonal']}; range {d['min']}..{d['max']}")
        L.append(f"- Missing outgoing ratings of the 7 non-respondents: {d['missing_outgoing_ratings_from_non_respondents']} "
                 "(never imputed with 0)")
        L.append(f"- Value counts: {d['value_counts']}")
        L.append(f"- Respondent sub-network: {d['respondent_subnetwork_offdiag_cells']} directed cells, "
                 f"{d['respondent_subnetwork_missing']} missing; mean {d['respondent_subnetwork_mean']}, "
                 f"sd {d['respondent_subnetwork_sd']}")
        L.append(f"- Denominators: all outgoing ratings of the 20 respondents = {d['observed_offdiag_ratings_all_targets']} "
                 f"(20 x 26); respondent sub-network = {d['respondent_subnetwork_offdiag_cells']} (20 x 19). "
                 f"Mean {d['mean_over_520']} (520) vs {d['mean_over_380']} (380); shares of 1..5 over 520: "
                 f"{d['share_by_rating_over_520_all_targets']}; over 380: {d['share_by_rating_over_380_respondent_subnetwork']}. "
                 "Statistics of the 20-node sub-network must always state the 380 denominator.")
        if d["near_constant_raters"]:
            L.append(f"- Near-constant raters (share of rating 1 over the 26 rated colleagues >= lowest threshold, or sd<0.5): "
                     f"{d['near_constant_raters']}  -> used ONLY in a separate sensitivity analysis, never excluded from the primary analysis")
    L.append("\n## Decisions")
    L.append(f"- Complete 20x20 respondent sub-network in both layers: {res['complete_respondent_subnetwork']} -> "
             "primary analysis on the induced 20-node sub-network, no imputation.")
    L.append("- The 27-node network is used only in a secondary sensitivity analysis with an explicit, "
             "documented imputation (reciprocal imputation, see build_networks.py).")
    L.append("- The rating scale has no 'no relation' option: 1 = 'Very Low' therefore also absorbs 'none'; the two cannot be "
             "separated with the present data.")
    L.append("- Coding assumptions (supported by the questionnaire screenshot, not by an independent codebook): "
             "`non_scientific` = 'social and cultural interaction'; Very Low=1, Low=2, Medium=3, High=4, Very High=5.")
    L.append("- The raw CSV is never modified; all cleaning happens in derived files under outputs/.")
    L.append(f"- Problems detected: {res['problems'] if res['problems'] else 'none'}")
    out_path(cfg, "audit", "audit_report.md").write_text("\n".join(L), encoding="utf-8")


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    res = audit(cfg)
    write_json(out_path(cfg, "audit", "audit_summary.json"), res)
    write_report(cfg, res)
    log(cfg, "data_audit", f"audit done: respondents={res['n_respondents']} problems={res['problems']}")
    if res["problems"] or not res["complete_respondent_subnetwork"]:
        raise SystemExit("Audit found problems - stop and inspect outputs/audit/audit_report.md")


if __name__ == "__main__":
    main()
