"""Step 6 - QAOA on the same QUBO instances (exact statevector simulation, NumPy; validated against Qiskit).

For every (scenario, K, p, mixer, lambda) the script runs `starts` initialisations of COBYLA on the exact
expectation <H_tilde> and then samples `shots` bitstrings from the optimised state with a recorded seed.

Starts (config qaoa.starts):
  p = 1 : all starts random, gamma_tilde ~ U(0, 1.5), beta ~ U(0, pi/2)
  p = 2 : start 0 = warm start (best p=1 angles padded with zeros -> starts from the p=1 state, so the
          p=2 optimum can only be at least as good in <H>); start 1 = INTERP initialisation
          (Zhou et al. 2020) from the best p=1 angles; the remaining starts are random.
Stopping rule: COBYLA stops when its trust-region radius falls below `tol` (converged) or after
`maxiter[p]` objective evaluations (budget exhausted). Both outcomes are recorded per start.

Per start the script stores the angles (normalised and physical), <H>, the exact probability of feasible
states (|x| = K), E[F | feasible], the probability of the optimal team(s), the best feasible team among the
shots (re-scored with the shared objective) and two random baselines drawn with their own seeds:
  * uniform_all      : the same number of shots drawn uniformly from all 2^N bitstrings (|+>^N measured)
  * uniform_matched  : exactly as many uniformly random FEASIBLE teams as this QAOA start produced feasible
                       shots (equal number of accepted feasible candidates).
Run times are written only to the internal log (hardware dependent; not used in the paper).
"""
from __future__ import annotations

import json
import time
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from build_qubo import get_scenario, qubo_coeffs, scenario_lambda
from common import base_parser, load_config, log, out_path, team_label, team_value
from qaoa_core import QAOASimulator, basis_bits


def bits_of(index, n):
    return [i for i in range(n) if (index >> i) & 1]


def interp(params, p):
    """INTERP initialisation for depth p+1 from optimised depth-p angles (Zhou et al., PRX 2020)."""
    g = np.concatenate([[0.0], params[:p], [0.0]])
    b = np.concatenate([[0.0], params[p:], [0.0]])
    gi = [((i - 1) / p) * g[i - 1] + ((p - i + 1) / p) * g[i] for i in range(1, p + 2)]
    bi = [((i - 1) / p) * b[i - 1] + ((p - i + 1) / p) * b[i] for i in range(1, p + 2)]
    return np.array(gi + bi)


def best_of(F_samples, Fopt):
    if F_samples.size == 0:
        return np.nan, False
    m = float(F_samples.max())
    return m, bool(np.isclose(m, Fopt))


def run_instance(cfg, sim, C, Fopt, K, p, starts, seed, ids, warm=None):
    qc = cfg["qaoa"]
    rng = np.random.default_rng(seed)
    n = sim.n
    opt_mask = sim.feasible & np.isclose(sim.F, Fopt)
    feas_idx = np.flatnonzero(sim.feasible)
    maxiter = int(cfg["qaoa"].get("_maxiter_override") or qc["maxiter"][p])
    res = []
    for st in range(starts):
        rnd = np.concatenate([rng.uniform(0.0, 1.5, p), rng.uniform(0.0, np.pi / 2, p)])  # always drawn (seed stream)
        kind = "random"
        x0 = rnd
        if warm is not None and p == 2 and st == 0:
            x0, kind = np.array([warm[0], 0.0, warm[1], 0.0]), "warm_start_p1_padded"
        elif warm is not None and p == 2 and st == 1 and qc.get("interp_start_p2", True):
            x0, kind = interp(np.asarray(warm), 1), "interp_from_p1"
        nev = {"n": 0}

        def f(x):
            nev["n"] += 1
            return sim.expectation(x)

        t0 = time.perf_counter()
        r = minimize(f, x0, method=qc["optimizer"], options={"maxiter": maxiter, "rhobeg": qc["rhobeg"], "tol": qc["tol"]})
        t_opt = time.perf_counter() - t0
        gam_t, bet = r.x[:p], r.x[p:]
        psi = sim.state(gam_t, bet)
        prob = np.abs(psi) ** 2
        norm_before = float(prob.sum())
        prob /= prob.sum()
        p_feas = float(prob[sim.feasible].sum())
        EF_feas = float((prob[sim.feasible] * sim.F[sim.feasible]).sum() / max(p_feas, 1e-300))
        # ---- QAOA sampling
        srng = np.random.default_rng([seed, st, 7])
        shots = srng.choice(prob.size, size=qc["shots"], p=prob)
        sw = sim.weight[shots]
        feas_shots = shots[sw == K]
        if feas_shots.size:
            Fs = sim.F[feas_shots]
            k = int(np.argmax(Fs))
            best_team = bits_of(int(feas_shots[k]), n)
            best_F = team_value(C, best_team)          # re-scored with the shared objective
            assert np.isclose(best_F, Fs[k])
        else:
            best_team, best_F = [], np.nan
        # ---- matched random baselines (own seeds)
        brng = np.random.default_rng([seed, st, 11])
        u_all = brng.integers(0, 2 ** n, qc["shots"])
        u_all_feas = u_all[sim.weight[u_all] == K]
        ua_F, ua_hit = best_of(sim.F[u_all_feas], Fopt)
        mrng = np.random.default_rng([seed, st, 13])
        u_match = feas_idx[mrng.integers(0, feas_idx.size, int(feas_shots.size))] if feas_shots.size else np.array([], int)
        um_F, um_hit = best_of(sim.F[u_match], Fopt)
        mp_feas = int(feas_idx[np.argmax(prob[sim.feasible])])
        res.append({
            "start": st, "init": kind, "x0": x0.tolist(), "gammas_tilde": gam_t.tolist(), "betas": bet.tolist(),
            "gammas_physical": sim.physical_gammas(gam_t), "scale_s": sim.scale,
            "exp_H_tilde": float(r.fun), "exp_energy": float(prob @ sim.E),
            "optimizer_success": bool(r.success), "optimizer_message": str(r.message), "n_evals": nev["n"],
            "maxiter": maxiter, "hit_maxiter": bool(nev["n"] >= maxiter), "state_norm_before_renormalisation": norm_before,
            "p_feasible_exact": p_feas, "p_feasible_uniform": comb(n, K) / 2 ** n,
            "E_F_given_feasible": EF_feas, "approx_ratio_feasible": EF_feas / Fopt,
            "p_optimal_exact": float(prob[opt_mask].sum()),
            "p_optimal_uniform_feasible": float(opt_mask.sum() / comb(n, K)),
            "shots": qc["shots"], "feasible_shots": int(feas_shots.size),
            "feasible_shot_rate": float(feas_shots.size / qc["shots"]),
            "distinct_feasible_in_shots": int(np.unique(feas_shots).size),
            "best_sampled_F": best_F, "best_sampled_gap": (Fopt - best_F) / Fopt if feas_shots.size else np.nan,
            "best_sampled_is_opt": bool(np.isclose(best_F, Fopt)) if feas_shots.size else False,
            "best_sampled_team": team_label(best_team, ids), "best_sampled_team_idx": " ".join(map(str, best_team)),
            "most_probable_feasible_team": team_label(bits_of(mp_feas, n), ids),
            "most_probable_feasible_F": team_value(C, bits_of(mp_feas, n)),
            "most_probable_feasible_is_opt": bool(np.isclose(team_value(C, bits_of(mp_feas, n)), Fopt)),
            "uniform_all_feasible_count": int(u_all_feas.size), "uniform_all_best_F": ua_F,
            "uniform_all_gap": (Fopt - ua_F) / Fopt if u_all_feas.size else np.nan, "uniform_all_hit": ua_hit,
            "uniform_matched_count": int(u_match.size), "uniform_matched_best_F": um_F,
            "uniform_matched_gap": (Fopt - um_F) / Fopt if u_match.size else np.nan, "uniform_matched_hit": um_hit,
            "sampling_seed": [seed, st, 7], "baseline_seeds": [[seed, st, 11], [seed, st, 13]],
            "runtime_opt_s_internal": t_opt,
        })
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--scenarios", nargs="*", default=["sci", "soc"])
    p.add_argument("--K", nargs="*", type=int, default=None)
    p.add_argument("--p", nargs="*", type=int, default=None)
    p.add_argument("--mixers", nargs="*", default=None)
    p.add_argument("--lambda-spec", default="main", help="'main' or e.g. '10K+1'")
    p.add_argument("--starts", type=int, default=None, help="override the number of starts for every depth")
    p.add_argument("--budget", default="main", choices=["main", "sensitivity"],
                   help="'main' -> qaoa.starts, 'sensitivity' -> qaoa.sensitivity_starts")
    p.add_argument("--maxiter", type=int, default=None, help="override the evaluation budget (pilot runs)")
    p.add_argument("--tag", default="main", help="suffix of the output file (lets jobs run in parallel)")
    args = p.parse_args()
    cfg = load_config(args)
    Ks = args.K or cfg["K_values"]
    depths = sorted(args.p or cfg["qaoa"]["depths"])
    mixers = args.mixers or cfg["qaoa"]["mixers"]
    start_cfg = cfg["qaoa"]["starts"] if args.budget == "main" else cfg["qaoa"]["sensitivity_starts"]
    if args.maxiter:
        cfg["qaoa"]["_maxiter_override"] = args.maxiter
    exact = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    X = None
    rows = []
    outcsv = out_path(cfg, "results", "qaoa", f"qaoa_runs_{args.tag}.csv")
    # pilot / smoke runs never overwrite the parameter files of the reported runs
    psub = "params" if not args.tag.startswith(("pilot", "smoke")) else f"params_{args.tag}"
    pdir = out_path(cfg, "results", "qaoa", psub, "x").parent
    for s in args.scenarios:
        C, ids, lam_main, cmax, _ = get_scenario(cfg, s)
        n = len(ids)
        if X is None:
            X = basis_bits(n).astype(np.float32)
        for K in Ks:
            lam = lam_main if args.lambda_spec == "main" else scenario_lambda(cfg, s, K, args.lambda_spec)
            c0, q, Qp = qubo_coeffs(C, K, lam)
            Fopt = float(exact.loc[(exact.scenario == s) & (exact.K == K), "F_opt"].iloc[0])
            for mixer in mixers:
                sim = QAOASimulator(c0, q, Qp, K, mixer=mixer, C=C, X=X)
                warm = None
                for depth in depths:
                    seed = int(cfg["master_seed"] + 1000 * K + 10 * depth + (0 if mixer == "x" else 5))
                    t0 = time.perf_counter()
                    starts = args.starts or int(start_cfg[depth])
                    res = run_instance(cfg, sim, C, Fopt, K, depth, starts, seed, ids, warm=warm)
                    wall = time.perf_counter() - t0
                    for r in res:
                        rows.append({"scenario": s, "K": K, "lambda": lam, "lambda_spec": args.lambda_spec,
                                     "lambda_in_circuit": lam if mixer == "x" else 0.0,
                                     "p": depth, "mixer": mixer, "seed": seed, "F_opt": Fopt,
                                     "optimizer": cfg["qaoa"]["optimizer"], "tol": cfg["qaoa"]["tol"],
                                     "rhobeg": cfg["qaoa"]["rhobeg"], "budget": args.budget, "starts": starts,
                                     "wall_time_all_starts_s_internal": wall,
                                     **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}})
                    best = min(res, key=lambda r: r["exp_H_tilde"])
                    if depth == 1:
                        warm = np.array(best["gammas_tilde"] + best["betas"])
                    tag = f"{s}_K{K}_p{depth}_{mixer}_lam{lam:g}"
                    with open(pdir / f"{tag}.json", "w") as f:
                        json.dump({"scenario": s, "K": K, "lambda": lam, "lambda_in_circuit": lam if mixer == "x" else 0.0,
                                   "p": depth, "mixer": mixer, "seed": seed, "n_starts": len(res),
                                   "scale_s": sim.scale, "best_start": best["start"], "best_init": best["init"],
                                   "gammas_tilde": best["gammas_tilde"], "gammas_physical": best["gammas_physical"],
                                   "betas": best["betas"], "exp_H_tilde": best["exp_H_tilde"],
                                   "p_feasible_exact": best["p_feasible_exact"],
                                   "approx_ratio_feasible": best["approx_ratio_feasible"],
                                   "p_optimal_exact": best["p_optimal_exact"],
                                   "optimizer_success": best["optimizer_success"], "n_evals": best["n_evals"],
                                   "qubo_file": f"qubo/{s}/qubo_K{K}_lam{lam:g}.csv"}, f, indent=2)
                    log(cfg, f"qaoa_{args.tag}",
                        f"{tag}: <Ht>={best['exp_H_tilde']:.4f} Pfeas={best['p_feasible_exact']:.3f} "
                        f"r={best['approx_ratio_feasible']:.4f} Popt={best['p_optimal_exact']:.2e} "
                        f"bestF={best['best_sampled_F']} (F*={Fopt}) converged={sum(r['optimizer_success'] for r in res)}/{len(res)} "
                        f"evals={[r['n_evals'] for r in res]} wall_internal={wall:.0f}s")
                    pd.DataFrame(rows).to_csv(outcsv, index=False)
                del sim


if __name__ == "__main__":
    main()
