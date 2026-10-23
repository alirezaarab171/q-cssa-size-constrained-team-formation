"""Re-derive every reported QAOA metric from the stored angles and seeds (no re-optimisation).

For each QAOA start stored in outputs/results/qaoa/qaoa_runs_*.csv (main, lambda sensitivity, combined
objective and the 800-evaluation pilot) the script

  1. rebuilds the QUBO instance and the simulator exactly as run_qaoa.py does,
  2. re-simulates the state from the stored optimised angles (gammas_tilde, betas),
  3. recomputes P(feasible), the conditional approximation ratio r = E[F | |x| = K] / F*,
     P_opt = probability of measuring ANY optimal team (the whole set of tied optima, not one bitstring),
     the largest probability of a single optimal bitstring, and the probability of the most likely feasible team,
  4. redraws the 4096 shots with the stored sampling seed [seed, start, 7] and the two random baselines with
     [seed, start, 11] (uniform over all 2^N bitstrings, same number of shots) and [seed, start, 13]
     (uniformly random feasible teams, as many as the feasible shots of this start),
  5. compares every recomputed value with the stored value and writes the differences.

Definitions used in the paper (three different quantities, never mixed):
  P_opt    : exact probability that one measurement (one shot) returns an optimal team; summed over ALL
             optimal teams when several teams tie (n_optimal > 1).
  Hit      : indicator that the best feasible team among the 4096 shots of a start is optimal; the hit rate is
             the share of starts with Hit = 1 (denominator = number of starts).
  Gap      : (F* - F(best sampled feasible team)) / F*.

Outputs:
  outputs/results/qaoa_metrics_recomputed.csv   one row per start with stored and recomputed values
  outputs/results/qaoa_reproduction_report.json maximum absolute differences and match counts
"""
from __future__ import annotations

import glob
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from build_qubo import get_scenario, qubo_coeffs
from common import base_parser, load_config, out_path
from qaoa_core import QAOASimulator, basis_bits
from run_qaoa import best_of


def state_metrics(sim, prob, Fopt, K):
    """Exact metrics of a normalised output distribution `prob` over all 2^N bitstrings.
    P_opt is the probability of the WHOLE set of optimal teams (every tied optimum is included)."""
    opt_mask = sim.feasible & np.isclose(sim.F, Fopt)
    p_feas = float(prob[sim.feasible].sum())
    EF = float((prob[sim.feasible] * sim.F[sim.feasible]).sum() / max(p_feas, 1e-300))
    return {"p_feasible": p_feas, "r": EF / Fopt, "p_opt_set": float(prob[opt_mask].sum()),
            "p_opt_single_max": float(prob[opt_mask].max()), "n_optimal": int(opt_mask.sum()),
            "p_most_likely_feasible_team": float(prob[sim.feasible].max())}


def recompute_start(sim, row, Fopt, K, n):
    """Re-simulate one stored start from its angles and redraw its shots and baselines with the stored seeds."""
    gt, bt = json.loads(row.gammas_tilde), json.loads(row.betas)
    psi = sim.state(gt, bt)
    prob = np.abs(psi) ** 2
    prob /= prob.sum()
    m = state_metrics(sim, prob, Fopt, K)
    opt_mask = sim.feasible & np.isclose(sim.F, Fopt)
    feas_idx = np.flatnonzero(sim.feasible)
    seed, st, shots_n = int(row.seed), int(row.start), int(row.shots)
    shots = np.random.default_rng([seed, st, 7]).choice(prob.size, size=shots_n, p=prob)
    feas_shots = shots[sim.weight[shots] == K]
    if feas_shots.size:
        bestF = float(sim.F[feas_shots].max())
        hit = bool(np.isclose(bestF, Fopt))
    else:
        bestF, hit = np.nan, False
    u_all = np.random.default_rng([seed, st, 11]).integers(0, 2 ** n, shots_n)
    ua_F, ua_hit = best_of(sim.F[u_all[sim.weight[u_all] == K]], Fopt)
    mrng = np.random.default_rng([seed, st, 13])
    u_m = feas_idx[mrng.integers(0, feas_idx.size, int(feas_shots.size))] if feas_shots.size else np.array([], int)
    um_F, um_hit = best_of(sim.F[u_m], Fopt)
    m.update({"feasible_shots": int(feas_shots.size), "optimal_shots": int(opt_mask[shots].sum()),
              "optimal_shot_frequency": int(opt_mask[shots].sum()) / shots_n, "best_F": bestF,
              "gap": (Fopt - bestF) / Fopt if feas_shots.size else np.nan, "hit": hit,
              "uniform_all_feasible_count": int((sim.weight[u_all] == K).sum()), "uniform_all_hit": ua_hit,
              "uniform_matched_count": int(u_m.size), "uniform_matched_hit": um_hit})
    return m


def load_runs(cfg):
    files = sorted(glob.glob(str(out_path(cfg, "results", "qaoa", "x").parent / "qaoa_runs_*.csv")))
    frames = []
    for f in files:
        name = Path(f).name
        if "smoke" in name or "timing" in name:
            continue
        d = pd.read_csv(f)
        d["source_file"] = name
        d["run_set"] = "pilot800" if "pilot" in name else d["lambda_spec"].map(lambda s: "main" if s == "main" else "lambda_sensitivity")
        frames.append(d)
    q = pd.concat(frames, ignore_index=True)
    # restarted jobs repeat finished starts with identical seeds; keep one copy (as summarise_results.py does)
    q = q.drop_duplicates(subset=["run_set", "scenario", "K", "lambda_spec", "lambda", "p", "mixer", "start", "maxiter"],
                          keep="last").reset_index(drop=True)
    q.loc[(q.run_set == "main") & q.scenario.str.startswith("comb"), "run_set"] = "combined"
    return q


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--limit", type=int, default=None, help="only the first N groups (quick test)")
    args = ap.parse_args()
    cfg = load_config(args)
    q = load_runs(cfg)
    X = basis_bits(20).astype(np.float32)
    rows = []
    groups = list(q.groupby(["scenario", "K", "lambda", "mixer"], sort=True))
    if args.limit:
        groups = groups[: args.limit]
    for (s, K, lam, mixer), g in groups:
        C, ids, _, _, _ = get_scenario(cfg, s)
        n = len(ids)
        c0, qv, Qp = qubo_coeffs(C, int(K), float(lam))
        sim = QAOASimulator(c0, qv, Qp, int(K), mixer=mixer, C=C, X=X)
        Fopt = float(g.F_opt.iloc[0])
        n_opt = int((sim.feasible & np.isclose(sim.F, Fopt)).sum())
        for _, r in g.iterrows():
            m = recompute_start(sim, r, Fopt, int(K), n)
            rows.append({
                "run_set": r.run_set, "source_file": r.source_file, "scenario": s, "K": int(K), "lambda": float(lam),
                "lambda_spec": r.lambda_spec, "mixer": mixer, "p": int(r.p), "start": int(r.start), "init": r.init,
                "seed": int(r.seed), "shots": int(r.shots), "maxiter": int(r.maxiter), "n_evals": int(r.n_evals),
                "optimizer_success": bool(r.optimizer_success), "hit_maxiter": bool(r.hit_maxiter),
                "optimizer_message": r.optimizer_message, "F_opt": Fopt,
                "r_uniform_feasible": float(sim.F[sim.feasible].mean() / Fopt),
                "p_feasible_uniform_all": comb(n, int(K)) / 2 ** n,
                "p_opt_uniform_feasible": n_opt / comb(n, int(K)), "p_opt_uniform_all": n_opt / 2 ** n,
                # stored values
                "p_feasible_stored": r.p_feasible_exact, "r_stored": r.approx_ratio_feasible,
                "p_opt_stored": r.p_optimal_exact, "best_F_stored": r.best_sampled_F,
                "hit_stored": bool(r.best_sampled_is_opt), "uniform_all_hit_stored": bool(r.uniform_all_hit),
                "uniform_matched_hit_stored": bool(r.uniform_matched_hit),
                "feasible_shots_stored": int(r.feasible_shots),
                **m,
            })
        print(f"{s} K={K} lam={lam:g} {mixer}: {len(g)} starts recomputed", flush=True)
        del sim
    d = pd.DataFrame(rows)
    d.to_csv(out_path(cfg, "results", "qaoa_metrics_recomputed.csv"), index=False)
    rep = {"rows": len(d)}
    for a, b in [("p_feasible", "p_feasible_stored"), ("r", "r_stored"), ("p_opt_set", "p_opt_stored"), ("best_F", "best_F_stored")]:
        diff = (d[a] - d[b]).abs()
        rep[f"max_abs_diff_{a}"] = float(diff.max())
    for a, b in [("hit", "hit_stored"), ("uniform_all_hit", "uniform_all_hit_stored"),
                 ("uniform_matched_hit", "uniform_matched_hit_stored"), ("feasible_shots", "feasible_shots_stored")]:
        rep[f"mismatches_{a}"] = int((d[a] != d[b]).sum())
    rep["p_opt_is_set_sum"] = "P_opt = sum of the probabilities of ALL optimal teams (tied optima included)"
    rep["instances_with_tied_optima"] = int((d.groupby(["scenario", "K"]).n_optimal.first() > 1).sum())
    with open(out_path(cfg, "results", "qaoa_reproduction_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
