"""Step 4 - exact optimum by full enumeration of all C(N,K) feasible teams.

For every scenario and K it records the optimum F*, number of tied optima, the
runner-up gap, team quality metrics, the distribution of F over all feasible
teams (= what a uniformly random team achieves), Pareto fronts between layers,
perturbation stability, penalty validation over all 2^N bitstrings and
secondary sensitivity analyses (27-node imputed network, 18-node network).
"""
from __future__ import annotations

import time
from itertools import chain, combinations
from math import comb

import numpy as np
import pandas as pd

from build_qubo import get_scenario, qubo_coeffs, scenario_lambda, scenario_names
from common import (base_parser, jaccard, load_config, load_layer, log, out_path, pair_matrix,
                    team_label, team_value_directed, write_json)


# ----------------------------------------------------------------------------- enumeration
_COMBO_CACHE = {}


def combos_array(n, K, start=None, stop=None):
    """All K-subsets of range(n) as an int16 array (cached: the perturbation analysis calls this 1600 times)."""
    key = (n, K)
    if key not in _COMBO_CACHE:
        it = chain.from_iterable(combinations(range(n), K))
        arr = np.fromiter(it, dtype=np.int16, count=comb(n, K) * K).reshape(-1, K)
        arr.flags.writeable = False
        _COMBO_CACHE[key] = arr
    return _COMBO_CACHE[key]


def iter_combo_chunks(n, K, chunk=1_000_000):
    it = combinations(range(n), K)
    while True:
        block = list(_take(it, chunk))
        if not block:
            return
        yield np.asarray(block, dtype=np.int16)


def _take(it, k):
    for _ in range(k):
        try:
            yield next(it)
        except StopIteration:
            return


def team_values(C, A):
    """F for every row (team) of the index array A."""
    K = A.shape[1]
    F = np.zeros(A.shape[0], dtype=float)
    for a in range(K):
        for b in range(a + 1, K):
            F += C[A[:, a], A[:, b]]
    return F


def exact_solve(C, K, keep_all=False):
    n = C.shape[0]
    t0 = time.perf_counter()
    if comb(n, K) <= 3_000_000:
        A = combos_array(n, K)
        F = team_values(C, A)
        best = F.max()
        ties = np.flatnonzero(np.isclose(F, best))
        second = F[~np.isclose(F, best)].max() if (~np.isclose(F, best)).any() else best
        res = {"F_opt": float(best), "n_optimal": int(ties.size), "team": tuple(int(v) for v in A[ties[0]]),
               "all_optimal": [tuple(int(v) for v in A[t]) for t in ties[:20]],
               "F_second": float(second), "n_states": int(A.shape[0]),
               "F_mean_all": float(F.mean()), "F_sd_all": float(F.std()), "F_min_all": float(F.min())}
        if keep_all:
            res["_A"], res["_F"] = A, F
    else:  # chunked (27-node sensitivity)
        best, team, cnt, tot, s, ss, second = -np.inf, None, 0, 0, 0.0, 0.0, -np.inf
        for A in iter_combo_chunks(n, K):
            F = team_values(C, A)
            tot += F.size; s += F.sum(); ss += (F ** 2).sum()
            m = F.max()
            if m > best + 1e-9:
                second = max(second, best, F[F < m - 1e-9].max() if (F < m - 1e-9).any() else -np.inf)
                best, team, cnt = m, tuple(int(v) for v in A[F.argmax()]), int(np.isclose(F, m).sum())
            elif np.isclose(m, best):
                cnt += int(np.isclose(F, m).sum())
                second = max(second, F[F < best - 1e-9].max() if (F < best - 1e-9).any() else -np.inf)
            else:
                second = max(second, m)
        mean = s / tot
        res = {"F_opt": float(best), "n_optimal": cnt, "team": team, "all_optimal": [team], "F_second": float(second),
               "n_states": int(tot), "F_mean_all": float(mean), "F_sd_all": float(np.sqrt(ss / tot - mean ** 2)),
               "F_min_all": np.nan}
    res["runtime_s"] = time.perf_counter() - t0
    return res


def team_metrics(team, Ws, Wo, thresholds=(4, 5)):
    t = np.asarray(sorted(team))
    K = t.size
    out = {}
    for nm, W in [("sci", Ws), ("soc", Wo)]:
        sub = W[np.ix_(t, t)]
        m = ~np.eye(K, dtype=bool)
        out[f"F_{nm}"] = float(sub[m].sum())
        out[f"D_{nm}"] = float(sub[m].mean())
        for th in thresholds:
            out[f"strong{th}_{nm}"] = float((sub[m] >= th).mean())
    return out


# ----------------------------------------------------------------------------- penalty validation
def all_bitstrings(n):
    idx = np.arange(2 ** n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.float32)


def full_energy_vector(C, K, lam, X=None):
    """E(x) for all 2^n bitstrings (qubit/bit i = (index >> i) & 1)."""
    n = C.shape[0]
    X = all_bitstrings(n) if X is None else X
    F = 0.5 * np.einsum("bi,bi->b", X @ C.astype(np.float32), X, dtype=np.float64)
    m = X.sum(1, dtype=np.float64)
    return -F + lam * (m - K) ** 2, m


# ----------------------------------------------------------------------------- perturbation
def perturb(W, rng, p):
    n = W.shape[0]
    D = rng.choice([-1, 0, 1], size=W.shape, p=[p / 2, 1 - p, p / 2])
    Wp = np.clip(W + D, 1, 5).astype(float)
    np.fill_diagonal(Wp, 0.0)
    return Wp


def pareto_front(Fs, Fo):
    order = np.lexsort((-Fo, -Fs))
    front, best_o = [], -np.inf
    for k in order:
        if Fo[k] > best_o + 1e-9:
            front.append(k)
            best_o = Fo[k]
    return np.array(front)


# ----------------------------------------------------------------------------- main
def main():
    p = base_parser(__doc__)
    p.add_argument("--K", nargs="*", type=int, default=None)
    p.add_argument("--skip-sensitivity", action="store_true")
    args = p.parse_args()
    cfg = load_config(args)
    Ks = args.K or cfg["K_values"]
    Ws, ids = load_layer(cfg, "sci")
    Wo, _ = load_layer(cfg, "soc")
    n = len(ids)
    rows, teams, all_opt = [], {}, {}
    for s in scenario_names(cfg):
        C, _, lam, cmax, desc = get_scenario(cfg, s)
        for K in Ks:
            r = exact_solve(C, K)
            met = team_metrics(r["team"], Ws, Wo, cfg["strong_thresholds"])
            c0, q, Qp = qubo_coeffs(C, K, lam)
            x = np.zeros(n); x[list(r["team"])] = 1
            rows.append({"scenario": s, "K": K, "lambda": lam, "F_opt": r["F_opt"],
                         "D_opt": r["F_opt"] / (K * (K - 1)) if s in ("sci", "soc", "rawsum") else np.nan,
                         "qubo_energy_opt": float(c0 + q @ x + x @ Qp @ x),
                         "n_optimal": r["n_optimal"], "F_second": r["F_second"],
                         "rel_gap_runner_up": (r["F_opt"] - r["F_second"]) / r["F_opt"],
                         "F_mean_random": r["F_mean_all"], "F_sd_random": r["F_sd_all"],
                         "z_score_opt": (r["F_opt"] - r["F_mean_all"]) / r["F_sd_all"],
                         "n_states": r["n_states"], "runtime_s": r["runtime_s"],
                         "team_idx": " ".join(map(str, r["team"])), "team": team_label(r["team"], ids),
                         "all_optimal_teams": " | ".join(team_label(t, ids) for t in r["all_optimal"]),
                         **met})
            teams[(s, K)] = r["team"]
            all_opt[(s, K)] = r["all_optimal"]
            log(cfg, "solve_exact", f"{s} K={K}: F*={r['F_opt']:.3f} ties={r['n_optimal']} team={team_label(r['team'], ids)}")
    ex = pd.DataFrame(rows)
    ex.to_csv(out_path(cfg, "results", "exact_results.csv"), index=False)

    # ---- overlap between scenario-optimal teams
    jr = []
    for K in Ks:
        for a in scenario_names(cfg):
            for b in scenario_names(cfg):
                jr.append({"K": K, "a": a, "b": b, "jaccard": jaccard(teams[(a, K)], teams[(b, K)])})
    pd.DataFrame(jr).to_csv(out_path(cfg, "results", "exact_team_jaccard.csv"), index=False)

    # ---- Pareto fronts between the two layers (directed sums == pair sums)
    Cs, Co = pair_matrix(Ws), pair_matrix(Wo)
    pr = []
    for K in Ks:
        A = combos_array(n, K)
        Fs, Fo = team_values(Cs, A), team_values(Co, A)
        fr = pareto_front(Fs, Fo)
        for k in fr:
            pr.append({"K": K, "F_sci": Fs[k], "F_soc": Fo[k], "team": team_label(A[k], ids),
                       "team_idx": " ".join(map(str, A[k]))})
    pd.DataFrame(pr).to_csv(out_path(cfg, "results", "pareto_fronts.csv"), index=False)

    # ---- penalty validation over ALL 2^N bitstrings
    X = all_bitstrings(n)
    pv = []
    for s in ["sci", "soc", "rawsum", "comb_a0.50"]:
        C, _, lam_main, cmax, _ = get_scenario(cfg, s)
        for K in Ks:
            for spec in ["main", "10K+1", "20K", "0.5K"]:
                lam = lam_main if spec == "main" else scenario_lambda(cfg, s, K, spec)
                E, m = full_energy_vector(C, K, lam, X)
                k = int(E.argmin())
                pv.append({"scenario": s, "K": K, "lambda_spec": spec, "lambda": lam,
                           "c_max_observed": float(C[np.triu_indices(n, 1)].max()),
                           "lambda_gt_cmax_obs_K": bool(lam > float(C[np.triu_indices(n, 1)].max()) * K),
                           "n_bitstrings_checked": int(E.size),
                           "argmin_weight": int(m[k]), "argmin_feasible": bool(m[k] == K),
                           "min_energy": float(E.min()),
                           "min_energy_matches_minus_Fopt": bool(np.isclose(E.min(), -ex.loc[(ex.scenario == s) & (ex.K == K), "F_opt"].iloc[0])),
                           "best_infeasible_minus_best_feasible": float(E[m != K].min() - E[m == K].min())})
    pd.DataFrame(pv).to_csv(out_path(cfg, "results", "penalty_validation.csv"), index=False)
    del X

    # ---- perturbation stability of the exact optimum
    rng = np.random.default_rng(cfg["master_seed"])
    st, reps = [], []
    R, pflip = cfg["perturbation"]["replicates"], cfg["perturbation"]["flip_prob"]
    for layer, W in [("sci", Ws), ("soc", Wo)]:
        for K in Ks:
            base_all = all_opt[(layer, K)]            # every tied optimum of the unperturbed problem
            base = teams[(layer, K)]
            js, js_first, js_avg, same = [], [], [], 0
            freq = np.zeros(n)
            for rep in range(R):
                Wp = perturb(W, rng, pflip)
                rp = exact_solve(pair_matrix(Wp), K)
                t = rp["team"]
                # tie-aware: best match between any optimum of the original and any optimum of the perturbed problem
                pair_j = [jaccard(a, b) for a in base_all for b in rp["all_optimal"]]
                js.append(max(pair_j))
                js_first.append(jaccard(base, t))
                js_avg.append(float(np.mean(pair_j)))     # complementary, less favourable: average over all optimum pairs
                same += any(set(a) == set(b) for a in base_all for b in rp["all_optimal"])
                freq[list(t)] += 1
                reps.append({"layer": layer, "K": K, "replicate": rep, "jaccard_tie_aware_max": js[-1],
                             "jaccard_first_listed": js_first[-1], "jaccard_mean_over_optimum_pairs": js_avg[-1],
                             "n_optimal_unperturbed": len(base_all), "n_optimal_perturbed": len(rp["all_optimal"])})
            st.append({"layer": layer, "K": K, "replicates": R, "flip_prob": pflip,
                       "mean_jaccard": float(np.mean(js)), "sd_jaccard": float(np.std(js)),
                       "mean_jaccard_first_listed_optimum": float(np.mean(js_first)),
                       "mean_jaccard_over_optimum_pairs": float(np.mean(js_avg)),
                       "min_jaccard": float(np.min(js)), "q10_jaccard": float(np.quantile(js, 0.10)),
                       "median_jaccard": float(np.median(js)),
                       "share_jaccard_eq1": float(np.mean(np.isclose(js, 1.0))),
                       "share_first_listed_eq1": float(np.mean(np.isclose(js_first, 1.0))),
                       "n_optimal_unperturbed": len(base_all),
                       "share_identical": same / R,
                       "core_members_ge80pct": team_label(np.flatnonzero(freq >= 0.8 * R), ids),
                       "member_frequency": " ".join(f"{ids[i]}:{freq[i] / R:.2f}" for i in np.argsort(-freq) if freq[i] > 0)})
            log(cfg, "solve_exact", f"stability {layer} K={K}: J={np.mean(js):.3f}")
    pd.DataFrame(st).to_csv(out_path(cfg, "results", "perturbation_stability.csv"), index=False)
    pd.DataFrame(reps).to_csv(out_path(cfg, "results", "perturbation_replicates.csv"), index=False)

    if args.skip_sensitivity:
        return
    # ---- secondary sensitivity analyses
    se = []
    kinds = ["27_imputed"] + [f"excl{int(round(t * 100)):03d}" for t in cfg["near_constant"]["share_lowest_thresholds"]]
    for kind in kinds:
        for layer in ["sci", "soc"]:
            W, kids = load_layer(cfg, layer, kind)
            for K in Ks:
                r = exact_solve(pair_matrix(W), K)
                prims = [{ids[i] for i in t} for t in all_opt[(layer, K)]]
                prim = prims[0]
                secs = [{kids[i] for i in t} for t in r["all_optimal"]]
                sec = secs[0]
                se.append({"network": kind, "n_nodes": len(kids), "layer": layer, "K": K, "F_opt": r["F_opt"],
                           "removed_respondents": " ".join(sorted(set(ids) - set(kids), key=lambda s: int(s[4:]))) if kind != "27_imputed" else "",
                           "team": " ".join(sorted(sec, key=lambda s: int(s[4:]))),
                           "jaccard_vs_primary": max(jaccard(a, b) for a in prims for b in secs),
                           "n_nonrespondents_in_team": len([v for v in sec if v not in ids]),
                           "n_optimal": r["n_optimal"], "runtime_s": r["runtime_s"], "n_states": r["n_states"]})
                log(cfg, "solve_exact", f"sensitivity {kind} {layer} K={K}: J={se[-1]['jaccard_vs_primary']:.2f}")
    pd.DataFrame(se).to_csv(out_path(cfg, "results", "sensitivity_networks.csv"), index=False)


if __name__ == "__main__":
    main()
