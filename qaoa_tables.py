"""QAOA tables and every QAOA number quoted in the manuscript, computed from the per-start file written by
recompute_qaoa_metrics.py (which reproduces the stored runs from their angles and seeds).

Definitions (kept separate everywhere):
  P_f      exact probability of a feasible bitstring (|x| = K) in the optimised state.
  r        conditional approximation ratio E[F | |x| = K] / F*; r_unif = mean F of all feasible teams / F*.
  P_opt    exact probability that ONE shot returns an optimal team, summed over ALL tied optimal teams.
  Hit      1 if the best feasible team among the 4096 shots of a start is optimal; hit rate = hits / starts.
  Gap      (F* - F(best sampled feasible team)) / F*.
Baselines (per start, own seeds):
  (a) uniform_all     : 4096 bitstrings drawn uniformly from all 2^20 (only feasible ones count);
  (b) uniform_matched : as many uniformly random feasible teams as the start produced feasible shots
                        (for the XY mixer every shot is feasible, so (b) = 4096 random feasible teams).
Unit of averaging: a "start" (one optimisation + 4096 shots). Instance means average the starts of one
(layer, K, p, mixer); because every instance has the same number of starts, the mean over instances equals the
mean over starts.

Outputs (outputs/tables/): qaoa_main_summary.csv (manuscript Table 7), qaoa_x_per_K.csv, qaoa_xy_per_K.csv,
qaoa_lambda_per_K.csv, qaoa_combined_per_K.csv (Appendix B), qaoa_instance_means.csv, qaoa_claims.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import base_parser, load_config, out_path


def instance_means(d):
    g = d.groupby(["run_set", "scenario", "lambda", "mixer", "p", "K"])
    m = g.agg(starts=("start", "size"), converged=("optimizer_success", "sum"), exhausted=("hit_maxiter", "sum"),
              p_f=("p_feasible", "mean"), p_f_sd=("p_feasible", "std"), p_f_min=("p_feasible", "min"),
              p_f_max=("p_feasible", "max"),
              r=("r", "mean"), r_sd=("r", "std"), r_unif=("r_uniform_feasible", "first"),
              p_opt=("p_opt_set", "mean"), p_opt_sd=("p_opt_set", "std"), p_opt_max=("p_opt_set", "max"),
              p_opt_single_max=("p_opt_single_max", "max"), p_opt_unif_feas=("p_opt_uniform_feasible", "first"),
              p_opt_unif_all=("p_opt_uniform_all", "first"), p_f_unif=("p_feasible_uniform_all", "first"),
              n_optimal=("n_optimal", "first"), hits=("hit", "sum"), hits_a=("uniform_all_hit", "sum"),
              hits_b=("uniform_matched_hit", "sum"), gap_mean=("gap", "mean"),
              feasible_shots_mean=("feasible_shots", "mean"), opt_freq_mean=("optimal_shot_frequency", "mean"),
              maxiter=("maxiter", "first"), shots=("shots", "first")).reset_index()
    m["dr"] = m.r - m.r_unif
    d = d.assign(cond_ratio=(d.p_opt_set / d.p_feasible) / d.p_opt_uniform_feasible)
    m = m.merge(d.groupby(["run_set", "scenario", "lambda", "mixer", "p", "K"]).cond_ratio.mean().rename("popt_given_feasible_vs_unif").reset_index())
    return m


def frac(n, N):
    return f"{int(n)}/{int(N)} ({100 * n / N:.0f}%)"


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    d = pd.read_csv(out_path(cfg, "results", "qaoa_metrics_recomputed.csv"))
    inst = instance_means(d)
    inst.to_csv(out_path(cfg, "tables", "qaoa_instance_means.csv"), index=False)
    main_d = d[(d.run_set == "main")]
    main_i = inst[inst.run_set == "main"]

    # ---------------------------------------------------------------- Table 7 (main text): layer x mixer x depth
    rows = []
    for (s, mx, p), g in main_d.groupby(["scenario", "mixer", "p"], sort=False):
        gi = main_i[(main_i.scenario == s) & (main_i.mixer == mx) & (main_i.p == p)]
        rows.append({"layer": s, "mixer": mx, "p": p, "instances": len(gi), "starts": len(g),
                     "starts_per_instance": int(gi.starts.iloc[0]), "shots_per_start": int(g.shots.iloc[0]),
                     "maxiter": int(g.maxiter.iloc[0]),
                     "converged": int(g.optimizer_success.sum()), "budget_exhausted": int(g.hit_maxiter.sum()),
                     "p_f_mean": g.p_feasible.mean(), "p_f_inst_min": gi.p_f.min(), "p_f_inst_max": gi.p_f.max(),
                     "dr_mean": gi.dr.mean(), "dr_inst_min": gi.dr.min(), "dr_inst_max": gi.dr.max(),
                     "p_opt_mean": g.p_opt_set.mean(), "p_opt_start_max": g.p_opt_set.max(),
                     "p_opt_unif_feas_min": gi.p_opt_unif_feas.min(), "p_opt_unif_feas_max": gi.p_opt_unif_feas.max(),
                     "hits": int(g.hit.sum()), "hits_a": int(g.uniform_all_hit.sum()), "hits_b": int(g.uniform_matched_hit.sum()),
                     "feasible_shots_mean": g.feasible_shots.mean(), "gap_mean": g.gap.mean()})
    t7 = pd.DataFrame(rows).sort_values(["layer", "mixer", "p"])
    t7.to_csv(out_path(cfg, "tables", "qaoa_main_summary.csv"), index=False)

    # ---------------------------------------------------------------- per-K tables (Appendix B)
    def per_k(sub, mixer):
        out = []
        for (s, K), g in sub[sub.mixer == mixer].groupby(["scenario", "K"]):
            row = {"layer": s, "K": K, "lambda": g["lambda"].iloc[0], "n_optimal": int(g.n_optimal.iloc[0]),
                   "r_unif": g.r_unif.iloc[0], "p_opt_unif_feas": g.p_opt_unif_feas.iloc[0],
                   "p_f_unif": g.p_f_unif.iloc[0]}
            for p in (1, 2):
                h = g[g.p == p]
                if not len(h):
                    continue
                h = h.iloc[0]
                row.update({f"p_f_p{p}": h.p_f, f"r_p{p}": h.r, f"r_sd_p{p}": h.r_sd, f"p_opt_p{p}": h.p_opt,
                            f"p_opt_sd_p{p}": h.p_opt_sd, f"hits_p{p}": int(h.hits), f"hits_a_p{p}": int(h.hits_a),
                            f"hits_b_p{p}": int(h.hits_b), f"starts_p{p}": int(h.starts),
                            f"converged_p{p}": int(h.converged), f"feasible_shots_p{p}": h.feasible_shots_mean})
            out.append(row)
        return pd.DataFrame(out)

    per_k(main_i, "x").to_csv(out_path(cfg, "tables", "qaoa_x_per_K.csv"), index=False)
    per_k(main_i, "xy_ring").to_csv(out_path(cfg, "tables", "qaoa_xy_per_K.csv"), index=False)
    lam_i = inst[inst.run_set == "lambda_sensitivity"]
    per_k(lam_i, "x").to_csv(out_path(cfg, "tables", "qaoa_lambda_per_K.csv"), index=False)
    comb_i = inst[inst.run_set == "combined"]
    cx, cxy = per_k(comb_i, "x"), per_k(comb_i, "xy_ring")
    cx.merge(cxy, on=["layer", "K"], suffixes=("_x", "_xy")).to_csv(out_path(cfg, "tables", "qaoa_combined_per_K.csv"), index=False)

    # ---------------------------------------------------------------- numbers quoted in the text
    X, XY = main_d[main_d.mixer == "x"], main_d[main_d.mixer == "xy_ring"]
    Xi, XYi = main_i[main_i.mixer == "x"], main_i[main_i.mixer == "xy_ring"]
    c = {"definitions": __doc__.split("Outputs")[0].strip()}
    for p in (1, 2):
        xi, xs, yi, ys = Xi[Xi.p == p], X[X.p == p], XYi[XYi.p == p], XY[XY.p == p]
        c[f"x_p{p}"] = {"starts": len(xs), "converged": int(xs.optimizer_success.sum()), "exhausted": int(xs.hit_maxiter.sum()),
                        "p_f_inst_min": xi.p_f.min(), "p_f_inst_max": xi.p_f.max(),
                        "p_f_start_min": xs.p_feasible.min(), "p_f_start_max": xs.p_feasible.max(),
                        "p_f_unif_min": xi.p_f_unif.min(), "p_f_unif_max": xi.p_f_unif.max(),
                        "abs_dr_inst_max": float(xi.dr.abs().max()), "abs_dr_start_max": float((xs.r - xs.r_uniform_feasible).abs().max()),
                        "dr_inst_min": xi.dr.min(), "dr_inst_max": xi.dr.max(),
                        "cond_ratio_min": xi.popt_given_feasible_vs_unif.min(), "cond_ratio_max": xi.popt_given_feasible_vs_unif.max(),
                        "p_opt_start_max": xs.p_opt_set.max(),
                        "hits": int(xs.hit.sum()), "hits_a": int(xs.uniform_all_hit.sum()), "hits_b": int(xs.uniform_matched_hit.sum())}
        c[f"xy_p{p}"] = {"starts": len(ys), "converged": int(ys.optimizer_success.sum()), "exhausted": int(ys.hit_maxiter.sum()),
                         "dr_mean": ys.r.mean() - ys.r_uniform_feasible.mean() if False else float((ys.r - ys.r_uniform_feasible).mean()),
                         "dr_inst_min": yi.dr.min(), "dr_inst_max": yi.dr.max(),
                         "p_opt_inst_mean_max": yi.p_opt.max(), "p_opt_start_max": ys.p_opt_set.max(),
                         "p_opt_enrichment_min": float((yi.p_opt / yi.p_opt_unif_feas).min()),
                         "p_opt_enrichment_max": float((yi.p_opt / yi.p_opt_unif_feas).max()),
                         "hits": int(ys.hit.sum()), "hits_b": int(ys.uniform_matched_hit.sum()),
                         "gap_mean": float(ys.gap.mean())}
    c["x_all"] = {"starts": len(X), "hits": int(X.hit.sum()), "hits_a": int(X.uniform_all_hit.sum()),
                  "hits_b": int(X.uniform_matched_hit.sum()), "abs_dr_inst_max": float(Xi.dr.abs().max()),
                  "abs_dr_start_max": float((X.r - X.r_uniform_feasible).abs().max()),
                  "p_f_inst_min": Xi.p_f.min(), "p_f_inst_max": Xi.p_f.max(), "p_opt_start_max": X.p_opt_set.max()}
    c["xy_all"] = {"starts": len(XY), "hits": int(XY.hit.sum()), "hits_b": int(XY.uniform_matched_hit.sum()),
                   "dr_mean_over_starts": float((XY.r - XY.r_uniform_feasible).mean()),
                   "dr_mean_over_instances": float(XYi.dr.mean()), "instances": len(XYi),
                   "dr_inst_min": XYi.dr.min(), "dr_inst_max": XYi.dr.max(),
                   "p_opt_start_max": XY.p_opt_set.max(), "p_opt_single_max": XY.p_opt_single_max.max(),
                   "p_opt_inst_mean_max": XYi.p_opt.max(),
                   "p_opt_argmax": XY.loc[XY.p_opt_set.idxmax(), ["scenario", "K", "p", "start", "n_optimal"]].astype(str).to_dict(),
                   "gap_mean": float(XY.gap.mean())}
    # spread of the final <H~> across the starts of an instance (X, p = 1)
    raw = pd.read_csv(out_path(cfg, "results", "qaoa_runs_all.csv"))
    r1 = raw[(raw.lambda_spec == "main") & (raw.mixer == "x") & (raw.p == 1) & raw.scenario.isin(["sci", "soc"])]
    sp = r1.groupby(["scenario", "K"]).exp_H_tilde.agg(lambda v: v.max() - v.min())
    c["x_p1_Ht_spread"] = {"median": float(sp.median()), "max": float(sp.max()), "argmax": list(map(str, sp.idxmax()))}
    L, Li = d[d.run_set == "lambda_sensitivity"], lam_i
    if len(L):
        c["lambda_10K1"] = {"starts": len(L), "starts_per_instance": int(Li.starts.iloc[0]),
                            "p_f_mean": float(L.p_feasible.mean()), "p_f_inst_min": Li.p_f.min(), "p_f_inst_max": Li.p_f.max(),
                            "p_f_mean_main": float(X.p_feasible.mean()),
                            "dr_inst_min": Li.dr.min(), "dr_inst_max": Li.dr.max(),
                            "converged": int(L.optimizer_success.sum()), "hits": int(L.hit.sum()),
                            "hits_b": int(L.uniform_matched_hit.sum())}
    P = d[d.run_set == "pilot800"]
    if len(P):
        P2 = P[P.p == 2]
        c["pilot800"] = {"source_file": P.source_file.iloc[0], "scenario": P.scenario.iloc[0], "K": int(P.K.iloc[0]),
                         "maxiter": int(P.maxiter.max()), "starts_p1": int((P.p == 1).sum()), "starts_p2": int(len(P2)),
                         "converged_p2": int(P2.optimizer_success.sum()), "r_p2_max": float(P2.r.max()),
                         "r_p2_mean": float(P2.r.mean()), "r_unif": float(P2.r_uniform_feasible.iloc[0]),
                         "main_budget_r_p2_mean": float(X[(X.scenario == P.scenario.iloc[0]) & (X.K == P.K.iloc[0]) & (X.p == 2)].r.mean()),
                         "evidence": "outputs/results/qaoa/qaoa_runs_pilot800.csv, outputs/logs/qaoa_pilot800.log; reproduced by recompute_qaoa_metrics.py"}
    C = d[d.run_set == "combined"]
    if len(C):
        Ci = comb_i
        c["combined"] = {"starts": len(C), "x_abs_dr_inst_max": float(Ci[Ci.mixer == "x"].dr.abs().max()),
                         "xy_dr_mean": float(Ci[Ci.mixer == "xy_ring"].dr.mean()),
                         "xy_hits": int(C[C.mixer == "xy_ring"].hit.sum()), "xy_starts": int((C.mixer == "xy_ring").sum()),
                         "x_hits": int(C[C.mixer == "x"].hit.sum()), "x_starts": int((C.mixer == "x").sum())}
    rep = json.load(open(out_path(cfg, "results", "qaoa_reproduction_report.json")))
    c["reproduction"] = rep
    with open(out_path(cfg, "tables", "qaoa_claims.json"), "w") as f:
        json.dump(c, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in c.items() if k != "definitions"}, indent=1, default=float))


if __name__ == "__main__":
    main()
