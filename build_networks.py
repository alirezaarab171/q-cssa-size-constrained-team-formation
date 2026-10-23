"""Step 2 - build the directed weight matrices of the two layers and describe them.

Outputs (outputs/networks/):
  W_sci_20.csv, W_soc_20.csv          induced respondent sub-network (PRIMARY)
  W_sci_27_observed.csv, ...          27x27 with NaN for unobserved outgoing ratings
  W_sci_27_imputed.csv, ...           SECONDARY sensitivity: reciprocal imputation
  W_sci_excl088.csv, W_sci_excl085.csv sensitivity: near-constant raters removed (data-driven rule, config)
  layer_comparison.csv, layer_cross_statistics.json, layer_inference.json, node_metrics.csv, id_map.csv
Convention: W[i, j] = rating given BY rater i TO target j (row -> column).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import base_parser, load_config, log, out_path, pair_matrix, write_json
from network_stats import layer_inference


def raw_matrices(cfg):
    raw = pd.read_csv(cfg["data_path"])
    cols = [f"prof{i}" for i in range(1, cfg["n_targets"] + 1)]
    resp = sorted(raw["name"].unique(), key=lambda s: int(s[4:]))
    out = {}
    for short, label in cfg["layers"].items():
        d = raw[raw["type"] == label].set_index("name")
        full = pd.DataFrame(np.nan, index=cols, columns=cols)
        for r in resp:
            full.loc[r, cols] = d.loc[r, cols].values.astype(float)
        for c in cols:
            full.loc[c, c] = 0.0
        out[short] = full
    return out, resp, cols


def reciprocal_impute(full: pd.DataFrame, resp):
    """Missing W_ij (i non-respondent) := observed W_ji (reciprocal rating).
    If j is also a non-respondent, use the median rating RECEIVED by j from respondents."""
    W = full.copy()
    rule = []
    for i in W.index:
        if i in resp:
            continue
        for j in W.columns:
            if i == j:
                continue
            if j in resp:
                W.loc[i, j] = full.loc[j, i]
                rule.append((i, j, "reciprocal"))
            else:
                W.loc[i, j] = float(np.median(full.loc[resp, j].values))
                rule.append((i, j, "median_received_by_target"))
    return W, rule


def near_constant_raters(cfg, threshold):
    """Raters whose share of the lowest rating among their 26 rated colleagues reaches `threshold` in at least
    one layer (computed from the raw file; nothing is hard-coded)."""
    raw = pd.read_csv(cfg["data_path"])
    cols = [f"prof{i}" for i in range(1, cfg["n_targets"] + 1)]
    flagged = {}
    for short, label in cfg["layers"].items():
        d = raw[raw["type"] == label].set_index("name")
        for r in d.index:
            row = d.loc[r, [c for c in cols if c != r]].values.astype(float)
            share = float((row == cfg["rating_min"]).mean())
            if share >= threshold - 1e-12:
                flagged.setdefault(r, []).append({"layer": short, "share_of_lowest_over_26": round(share, 3)})
    return flagged


def describe_layers(W_sci, W_soc):
    n = W_sci.shape[0]
    m = ~np.eye(n, dtype=bool)
    rows = []
    for name, W in [("sci", W_sci), ("soc", W_soc)]:
        v = W[m]
        iu = np.triu_indices(n, 1)
        rows.append({
            "layer": name, "n_nodes": n, "n_directed_ties": int(m.sum()),
            "mean": v.mean(), "sd": v.std(ddof=1), "median": np.median(v), "min": v.min(), "max": v.max(),
            **{f"share_{k}": float((v == k).mean()) for k in range(1, 6)},
            "share_ge4": float((v >= 4).mean()), "share_eq5": float((v == 5).mean()),
            "reciprocity_pearson": float(np.corrcoef(W[iu], W.T[iu])[0, 1]),
            "mean_abs_asymmetry": float(np.abs(W - W.T)[m].mean()),
            "c_min": float(pair_matrix(W)[iu].min()), "c_max": float(pair_matrix(W)[iu].max()),
        })
    a, b = W_sci[m], W_soc[m]
    wil = stats.wilcoxon(b, a)
    s_in, s_out = W_sci.sum(0), W_sci.sum(1)
    o_in, o_out = W_soc.sum(0), W_soc.sum(1)
    strong_sci = set(zip(*np.where((W_sci >= 4) & m)))
    strong_soc = set(zip(*np.where((W_soc >= 4) & m)))
    cross = {
        "pearson_tie_level": float(stats.pearsonr(a, b)[0]),
        "spearman_tie_level": float(stats.spearmanr(a, b)[0]),
        "kendall_tau_b_tie_level": float(stats.kendalltau(a, b)[0]),
        "share_identical": float((a == b).mean()),
        "share_soc_gt_sci": float((b > a).mean()),
        "share_soc_lt_sci": float((b < a).mean()),
        "wilcoxon_soc_vs_sci_stat": float(wil.statistic), "wilcoxon_p": float(wil.pvalue),
        "spearman_in_strength": float(stats.spearmanr(s_in, o_in)[0]),
        "spearman_out_strength": float(stats.spearmanr(s_out, o_out)[0]),
        "jaccard_strong_tie_sets_ge4": len(strong_sci & strong_soc) / max(1, len(strong_sci | strong_soc)),
        "pearson_pair_c": float(np.corrcoef(pair_matrix(W_sci)[np.triu_indices(n, 1)],
                                             pair_matrix(W_soc)[np.triu_indices(n, 1)])[0, 1]),
    }
    return pd.DataFrame(rows), cross


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    full, resp, cols = raw_matrices(cfg)
    pd.DataFrame({"index": range(len(resp)), "person_id": resp,
                  "anon_label": [f"P{k + 1:02d}" for k in range(len(resp))]}).to_csv(
        out_path(cfg, "networks", "id_map.csv"), index=False)

    mats = {}
    for short, F in full.items():
        W20 = F.loc[resp, resp].astype(float)
        assert not W20.isna().any().any(), "respondent sub-network must be complete"
        W20.to_csv(out_path(cfg, "networks", f"W_{short}_20.csv"))
        F.to_csv(out_path(cfg, "networks", f"W_{short}_27_observed.csv"))
        Wi, rule = reciprocal_impute(F, resp)
        Wi.to_csv(out_path(cfg, "networks", f"W_{short}_27_imputed.csv"))
        pd.DataFrame(rule, columns=["rater", "target", "rule"]).to_csv(
            out_path(cfg, "networks", f"imputation_log_{short}.csv"), index=False)
        for thr in cfg["near_constant"]["share_lowest_thresholds"]:
            flagged = near_constant_raters(cfg, thr)
            keep = [r for r in resp if r not in flagged]
            F.loc[keep, keep].astype(float).to_csv(out_path(cfg, "networks", f"W_{short}_excl{int(round(thr * 100)):03d}.csv"))
        mats[short] = W20.values
    nc_log = {f"{thr:.2f}": near_constant_raters(cfg, thr) for thr in cfg["near_constant"]["share_lowest_thresholds"]}
    write_json(out_path(cfg, "networks", "near_constant_raters.json"), nc_log)

    desc, cross = describe_layers(mats["sci"], mats["soc"])
    desc.to_csv(out_path(cfg, "tables", "layer_comparison.csv"), index=False)
    write_json(out_path(cfg, "tables", "layer_cross_statistics.json"), cross)
    inf = layer_inference(mats["sci"], mats["soc"], cfg)
    write_json(out_path(cfg, "tables", "layer_inference.json"), inf)
    log(cfg, "build_networks", f"network-aware inference: signflip p={inf['signflip']['p_value_two_sided_exact']:.2e}, "
                               f"mean diff={inf['vertex_bootstrap']['mean_diff']}, QAP p={inf['qap_spearman']['p_value_two_sided']:.4f}")

    nm = pd.DataFrame({
        "person_id": resp,
        "sci_in_strength": mats["sci"].sum(0), "sci_out_strength": mats["sci"].sum(1),
        "soc_in_strength": mats["soc"].sum(0), "soc_out_strength": mats["soc"].sum(1),
        "sci_strong_in_ge4": (mats["sci"] >= 4).sum(0), "soc_strong_in_ge4": (mats["soc"] >= 4).sum(0),
    })
    nm.to_csv(out_path(cfg, "tables", "node_metrics.csv"), index=False)
    log(cfg, "build_networks", f"networks written; cross-layer: {cross}")


if __name__ == "__main__":
    main()
