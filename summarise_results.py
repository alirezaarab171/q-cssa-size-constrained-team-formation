"""Step 7 - merge exact / classical / QAOA outputs into the tables used in the paper.

Writes outputs/tables/:
  k_analysis.csv               F(K), D(K), strong-tie shares, stability per layer and K
  combined_tradeoff.csv        how much of each layer's optimum every alpha-scenario keeps
  qaoa_summary.csv             QAOA per scenario/K/p/mixer/lambda (best/mean/sd over starts)
  algorithm_comparison.csv     exact + 7 classical methods + QAOA on the same objective
  circuit_resources.csv        gate counts and depth of the Qiskit circuits (logical and transpiled)
  logs/timing_internal.csv     run times (INTERNAL ONLY: hardware/load dependent, never used in the paper)
No wall-clock time appears in any table used by the manuscript.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from math import comb

import numpy as np
import pandas as pd

from common import base_parser, jaccard, load_config, mean_pairwise_jaccard, out_path


def k_analysis(cfg):
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    st = pd.read_csv(out_path(cfg, "results", "perturbation_stability.csv"))
    rows = []
    for layer in ["sci", "soc"]:
        e = ex[ex.scenario == layer].set_index("K")
        s = st[st.layer == layer].set_index("K")
        for K in e.index:
            r = e.loc[K]
            rows.append({"layer": layer, "K": K, "F_opt": r.F_opt, "D_opt": r.F_opt / (K * (K - 1)),
                         "F_random_mean": r.F_mean_random, "D_random_mean": r.F_mean_random / (K * (K - 1)),
                         "lift_vs_random": r.F_opt / r.F_mean_random,
                         "strong4": r[f"strong4_{layer}"], "strong5": r[f"strong5_{layer}"],
                         "other_layer_D": r[f"D_{'soc' if layer == 'sci' else 'sci'}"],
                         "n_optimal": r.n_optimal, "rel_gap_runner_up": r.rel_gap_runner_up,
                         "perturb_mean_jaccard": s.loc[K, "mean_jaccard"],
                         "perturb_share_identical": s.loc[K, "share_identical"],
                         "core_members_ge80pct": s.loc[K, "core_members_ge80pct"],
                         "perturb_mean_jaccard_first_listed": s.loc[K, "mean_jaccard_first_listed_optimum"],
                         "team": r.team, "n_states": r.n_states})
    df = pd.DataFrame(rows)
    # marginal gain in D when K increases (exploratory "elbow" diagnostic, not a proof of an optimal K)
    df["delta_F"] = df.groupby("layer")["F_opt"].diff()
    df.to_csv(out_path(cfg, "tables", "k_analysis.csv"), index=False)
    return df


def combined_tradeoff(cfg):
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    rows = []
    for _, r in ex.iterrows():
        K = r.K
        Fs_opt = ex[(ex.scenario == "sci") & (ex.K == K)].F_opt.iloc[0]
        Fo_opt = ex[(ex.scenario == "soc") & (ex.K == K)].F_opt.iloc[0]
        ts = set(ex[(ex.scenario == "sci") & (ex.K == K)].team.iloc[0].split())
        to = set(ex[(ex.scenario == "soc") & (ex.K == K)].team.iloc[0].split())
        t = set(r.team.split())
        rows.append({"scenario": r.scenario, "K": K, "team": r.team,
                     "F_sci": r.F_sci, "F_soc": r.F_soc,
                     "share_of_sci_opt": r.F_sci / Fs_opt, "share_of_soc_opt": r.F_soc / Fo_opt,
                     "min_share": min(r.F_sci / Fs_opt, r.F_soc / Fo_opt),
                     "jaccard_vs_sci_team": jaccard(t, ts), "jaccard_vs_soc_team": jaccard(t, to),
                     "D_sci": r.D_sci, "D_soc": r.D_soc, "strong4_sci": r.strong4_sci, "strong4_soc": r.strong4_soc})
    df = pd.DataFrame(rows)
    pf = pd.read_csv(out_path(cfg, "results", "pareto_fronts.csv"))
    df = df.merge(pf.groupby("K").size().rename("pareto_front_size").reset_index(), on="K")
    # is the scenario team on the Pareto front?
    on = []
    for _, r in df.iterrows():
        f = pf[pf.K == r.K]
        on.append(bool(((np.isclose(f.F_sci, r.F_sci)) & (np.isclose(f.F_soc, r.F_soc))).any()))
    df["on_pareto_front"] = on
    df.to_csv(out_path(cfg, "tables", "combined_tradeoff.csv"), index=False)
    return df


def _qaoa_files(cfg):
    files = sorted(glob.glob(str(out_path(cfg, "results", "qaoa", "x").parent / "qaoa_runs_*.csv")))
    return [f for f in files if not any(t in Path(f).name for t in ("timing", "pilot", "smoke"))]


def qaoa_summary(cfg):
    files = _qaoa_files(cfg)
    if not files:
        return None, None
    q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # a run that was restarted after a time limit repeats an already finished (scenario, K, p) with the same
    # seeds; keep one copy (the later file, which is identical by construction)
    q = q.drop_duplicates(subset=["scenario", "K", "lambda_spec", "lambda", "p", "mixer", "start"], keep="last")
    q.to_csv(out_path(cfg, "results", "qaoa_runs_all.csv"), index=False)
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    keys = ["scenario", "K", "lambda_spec", "lambda", "p", "mixer"]
    rows = []
    for k, g in q.groupby(keys):
        b = g.loc[g.exp_H_tilde.idxmin()]
        e = ex[(ex.scenario == k[0]) & (ex.K == k[1])].iloc[0]
        teams = [tuple(map(int, str(t).split())) for t in g.best_sampled_team_idx.dropna()]
        rows.append({**dict(zip(keys, k)), "starts": len(g), "budget": g.budget.iloc[0], "shots": int(g.shots.iloc[0]),
                     "optimizer": g.optimizer.iloc[0], "maxiter": int(g.maxiter.iloc[0]),
                     "evals_mean": g.n_evals.mean(), "converged_starts": int(g.optimizer_success.sum()),
                     "budget_exhausted_starts": int(g.hit_maxiter.sum()), "best_start_init": b.init,
                     "exp_Ht_best": b.exp_H_tilde, "exp_Ht_mean": g.exp_H_tilde.mean(), "exp_Ht_sd": g.exp_H_tilde.std(),
                     "p_feas_best_start": b.p_feasible_exact, "p_feas_mean": g.p_feasible_exact.mean(),
                     "p_feas_sd": g.p_feasible_exact.std(), "p_feas_uniform": b.p_feasible_uniform,
                     "approx_ratio_best_start": b.approx_ratio_feasible, "approx_ratio_mean": g.approx_ratio_feasible.mean(),
                     "approx_ratio_sd": g.approx_ratio_feasible.std(),
                     "approx_ratio_random_feasible": e.F_mean_random / e.F_opt,
                     "p_opt_best_start": b.p_optimal_exact, "p_opt_mean": g.p_optimal_exact.mean(),
                     "p_opt_uniform_feasible": b.p_optimal_uniform_feasible,
                     "p_opt_uniform_all": e.n_optimal / 2 ** 20,
                     "feasible_shot_rate_mean": g.feasible_shot_rate.mean(),
                     "feasible_shots_mean": g.feasible_shots.mean(),
                     "best_sampled_F_max": g.best_sampled_F.max(), "best_sampled_F_mean": g.best_sampled_F.mean(),
                     "best_sampled_F_sd": g.best_sampled_F.std(), "F_opt": e.F_opt,
                     "gap_best": (e.F_opt - g.best_sampled_F.max()) / e.F_opt,
                     "gap_mean": ((e.F_opt - g.best_sampled_F) / e.F_opt).mean(),
                     "hit_rate_starts": g.best_sampled_is_opt.mean(),
                     "most_probable_is_opt_share": g.most_probable_feasible_is_opt.mean(),
                     "uniform_all_feasible_mean": g.uniform_all_feasible_count.mean(),
                     "uniform_all_gap_mean": g.uniform_all_gap.mean(), "uniform_all_hit_rate": g.uniform_all_hit.mean(),
                     "uniform_matched_count_mean": g.uniform_matched_count.mean(),
                     "uniform_matched_gap_mean": g.uniform_matched_gap.mean(),
                     "uniform_matched_hit_rate": g.uniform_matched_hit.mean(),
                     "team_stability_jaccard": mean_pairwise_jaccard(teams),
                     "best_team_best_start": b.best_sampled_team,
                     "gammas_tilde_best": b.gammas_tilde, "betas_best": b.betas,
                     "gammas_physical_best": b.gammas_physical})
    s = pd.DataFrame(rows)
    s.to_csv(out_path(cfg, "tables", "qaoa_summary.csv"), index=False)
    return q, s


def algorithm_comparison(cfg, q):
    cl = pd.read_csv(out_path(cfg, "results", "classical_summary.csv"))
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    rows = []
    for _, e in ex.iterrows():
        rows.append({"scenario": e.scenario, "K": e.K, "method": "exact_enumeration", "runs": 1,
                     "F_best": e.F_opt, "F_mean": e.F_opt, "F_sd": 0.0, "F_opt": e.F_opt, "gap_best": 0.0,
                     "gap_mean": 0.0, "hit_rate": 1.0, "feasible_rate": 1.0, "evals_mean": e.n_states,
                     "team_stability_jaccard": 1.0 if e.n_optimal == 1 else np.nan})
    cl = cl.rename(columns={})
    for _, r in cl.iterrows():
        rows.append({"scenario": r.scenario, "K": r.K, "method": r.method, "runs": r.runs, "F_best": r.F_best,
                     "F_mean": r.F_mean, "F_sd": r.F_sd, "F_opt": r.F_opt, "gap_best": r.gap_best,
                     "gap_mean": r.gap_mean, "hit_rate": r.hit_rate, "feasible_rate": r.feasible_rate,
                     "evals_mean": r.evals_mean, "team_stability_jaccard": r.team_stability_jaccard})
    if q is not None:
        qm = q[q.lambda_spec == "main"]
        for (s, K, p, mixer), g in qm.groupby(["scenario", "K", "p", "mixer"]):
            Fo = g.F_opt.iloc[0]
            teams = [tuple(map(int, str(t).split())) for t in g.best_sampled_team_idx.dropna()]
            rows.append({"scenario": s, "K": K, "method": f"qaoa_p{p}_{mixer}", "runs": len(g),
                         "F_best": g.best_sampled_F.max(), "F_mean": g.best_sampled_F.mean(),
                         "F_sd": g.best_sampled_F.std(), "F_opt": Fo,
                         "gap_best": (Fo - g.best_sampled_F.max()) / Fo,
                         "gap_mean": ((Fo - g.best_sampled_F) / Fo).mean(),
                         "hit_rate": g.best_sampled_is_opt.mean(), "feasible_rate": g.feasible_shot_rate.mean(),
                         "evals_mean": g.n_evals.mean(), "team_stability_jaccard": mean_pairwise_jaccard(teams)})
            # matched random baselines of exactly these QAOA starts
            for bname, gapc, hitc, cntc in [("uniform_matched", "uniform_matched_gap", "uniform_matched_hit", "uniform_matched_count"),
                                            ("uniform_all", "uniform_all_gap", "uniform_all_hit", "uniform_all_feasible_count")]:
                rows.append({"scenario": s, "K": K, "method": f"{bname}__qaoa_p{p}_{mixer}", "runs": len(g),
                             "F_best": np.nan, "F_mean": np.nan, "F_sd": np.nan, "F_opt": Fo,
                             "gap_best": g[gapc].min(), "gap_mean": g[gapc].mean(), "hit_rate": g[hitc].mean(),
                             "feasible_rate": (g[cntc] / g.shots).mean(), "evals_mean": g[cntc].mean(),
                             "team_stability_jaccard": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out_path(cfg, "tables", "algorithm_comparison.csv"), index=False)
    # aggregate over K per scenario/method
    agg = df.groupby(["scenario", "method"]).agg(
        gap_mean=("gap_mean", "mean"), gap_best=("gap_best", "mean"), hit_rate=("hit_rate", "mean"),
        feasible_rate=("feasible_rate", "mean"), evals_mean=("evals_mean", "mean"),
        stability=("team_stability_jaccard", "mean")).reset_index()
    agg.to_csv(out_path(cfg, "tables", "algorithm_comparison_aggregated.csv"), index=False)
    return df, agg


def timing_internal(cfg):
    """Run times are kept ONLY as an internal reproducibility log (cloud VM, shared load)."""
    from common import env_info
    rows = []
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    rows += [{"step": "exact", "scenario": r.scenario, "K": r.K, "seconds": r.runtime_s} for _, r in ex.iterrows()]
    cl = pd.read_csv(out_path(cfg, "results", "classical_runs.csv"))
    for (s_, K, m), g in cl.groupby(["scenario", "K", "method"]):
        rows.append({"step": f"classical_{m}", "scenario": s_, "K": K, "seconds": g.runtime_s.mean()})
    files = _qaoa_files(cfg)
    if files:
        q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        q = q.drop_duplicates(subset=["scenario", "K", "lambda_spec", "lambda", "p", "mixer", "start"], keep="last")
        for (s_, K, p, mx, ls), g in q.groupby(["scenario", "K", "p", "mixer", "lambda_spec"]):
            rows.append({"step": f"qaoa_p{p}_{mx}_{ls}", "scenario": s_, "K": K, "seconds": g.runtime_opt_s_internal.mean()})
    df = pd.DataFrame(rows)
    env = env_info()
    df["machine"] = f"{env['platform']} | cpu_count={env['cpu_count']} | cloud VM, shared load"
    df.to_csv(out_path(cfg, "logs", "timing_internal.csv"), index=False)


def circuit_resources(cfg):
    f = out_path(cfg, "circuits", "circuits_index.csv")
    if f.exists():
        pd.read_csv(f).to_csv(out_path(cfg, "tables", "circuit_resources.csv"), index=False)


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    k_analysis(cfg)
    combined_tradeoff(cfg)
    q, s = qaoa_summary(cfg)
    algorithm_comparison(cfg, q)
    circuit_resources(cfg)
    timing_internal(cfg)
    print("tables written to", out_path(cfg, "tables", "x").parent)


if __name__ == "__main__":
    main()
