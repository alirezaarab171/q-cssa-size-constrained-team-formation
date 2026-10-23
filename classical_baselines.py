"""Step 5 - classical heuristics on exactly the same objective F and the same feasibility rule.

All heuristics search only inside the feasible set {|T| = K} (swap moves keep the
size fixed), and every returned team is re-scored with common.team_value(C, T).
Methods: random feasible teams, greedy, multi-start randomised greedy (GRASP-style),
1-swap local search, simulated annealing, tabu search, genetic algorithm.
"""
from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd

from build_qubo import get_scenario, scenario_names
from common import (base_parser, is_feasible, load_config, log, mean_pairwise_jaccard, out_path,
                    team_label, team_value)


class Counter:
    def __init__(self):
        self.n = 0


# ----------------------------------------------------------------------------- helpers
def random_team(n, K, rng):
    return list(rng.choice(n, K, replace=False))


def strengths(C, team):
    return C[:, team].sum(1)


def best_swap(C, team, s):
    """Return (delta, out_node, in_node) of the best 1-swap."""
    inside = np.array(team)
    outside = np.setdiff1d(np.arange(C.shape[0]), inside)
    # delta(u->v) = s[v] - C[u,v] - s[u]
    D = s[outside][None, :] - C[np.ix_(inside, outside)] - s[inside][:, None]
    k = np.unravel_index(np.argmax(D), D.shape)
    return float(D[k]), int(inside[k[0]]), int(outside[k[1]]), D, inside, outside


# ----------------------------------------------------------------------------- methods
def m_random(C, K, rng, cfg, ctr):
    n = C.shape[0]
    best, bt = -np.inf, None
    for _ in range(cfg["classical"]["random_samples"]):
        t = random_team(n, K, rng)
        f = team_value(C, t); ctr.n += 1
        if f > best:
            best, bt = f, t
    return bt


def m_greedy(C, K, rng, cfg, ctr, start=None, rcl_alpha=0.0):
    n = C.shape[0]
    if start is None:
        iu = np.triu_indices(n, 1)
        k = np.argmax(C[iu]); team = [int(iu[0][k]), int(iu[1][k])]
    else:
        team = [int(start)]
    while len(team) < K:
        s = strengths(C, team); ctr.n += n
        cand = [v for v in range(n) if v not in team]
        g = s[cand]
        if rcl_alpha > 0:
            thr = g.max() - rcl_alpha * (g.max() - g.min())
            pool = [c for c, v in zip(cand, g) if v >= thr - 1e-12]
            team.append(int(rng.choice(pool)))
        else:
            team.append(int(cand[int(np.argmax(g))]))
    return team


def m_multistart_greedy(C, K, rng, cfg, ctr):
    n = C.shape[0]
    best, bt = -np.inf, None
    for _ in range(cfg["classical"]["multistart_greedy_starts"]):
        t = m_greedy(C, K, rng, cfg, ctr, start=rng.integers(n), rcl_alpha=0.2)
        f = team_value(C, t)
        if f > best:
            best, bt = f, t
    return bt


def m_local_search(C, K, rng, cfg, ctr, team=None):
    team = random_team(C.shape[0], K, rng) if team is None else list(team)
    while True:
        s = strengths(C, team)
        d, u, v, *_ = best_swap(C, team, s); ctr.n += K * (C.shape[0] - K)
        if d <= 1e-12:
            return team
        team[team.index(u)] = v


def m_sa(C, K, rng, cfg, ctr):
    c = cfg["classical"]
    n = C.shape[0]
    scale = C[np.triu_indices(n, 1)].mean() / 4.0      # raw layers have mean c ~ 4
    T0, T1, it = c["sa_T0"] * scale, c["sa_Tend"] * scale, c["sa_iterations"]
    team = random_team(n, K, rng)
    s = strengths(C, team)
    f = team_value(C, team)
    best, bt = f, list(team)
    inset = np.zeros(n, bool); inset[team] = True
    for k in range(it):
        T = T0 * (T1 / T0) ** (k / max(1, it - 1))
        ui = rng.integers(K); u = team[ui]
        v = int(rng.choice(np.flatnonzero(~inset)))
        d = s[v] - C[u, v] - s[u]; ctr.n += 1
        if d >= 0 or rng.random() < np.exp(d / T):
            team[ui] = v; inset[u] = False; inset[v] = True
            s += C[:, v] - C[:, u]; f += d
            if f > best + 1e-12:
                best, bt = f, list(team)
    return bt


def m_tabu(C, K, rng, cfg, ctr):
    c = cfg["classical"]
    n = C.shape[0]
    team = random_team(n, K, rng)
    f = team_value(C, team)
    best, bt = f, list(team)
    tabu_until = np.zeros(n, int)
    for it in range(c["tabu_iterations"]):
        s = strengths(C, team)
        _, _, _, D, inside, outside = best_swap(C, team, s); ctr.n += D.size
        allowed = (tabu_until[inside][:, None] <= it) & (tabu_until[outside][None, :] <= it)
        aspir = (f + D) > best + 1e-12
        M = np.where(allowed | aspir, D, -np.inf)
        if not np.isfinite(M).any():
            continue
        a, b = np.unravel_index(np.argmax(M), M.shape)
        u, v = int(inside[a]), int(outside[b])
        team[team.index(u)] = v; f += D[a, b]
        tabu_until[u] = it + c["tabu_tenure"]; tabu_until[v] = it + c["tabu_tenure"]
        if f > best + 1e-12:
            best, bt = f, list(team)
    return bt


def m_ga(C, K, rng, cfg, ctr):
    c = cfg["classical"]
    n, P = C.shape[0], c["ga_population"]
    pop = [random_team(n, K, rng) for _ in range(P)]
    fit = np.array([team_value(C, t) for t in pop]); ctr.n += P

    def tourn():
        i, j = rng.integers(P, size=2)
        return pop[i] if fit[i] >= fit[j] else pop[j]

    for _ in range(c["ga_generations"]):
        elite = np.argsort(-fit)[:2]
        new = [list(pop[elite[0]]), list(pop[elite[1]])]
        while len(new) < P:
            a, b = tourn(), tourn()
            common_ = list(set(a) & set(b))
            rest = list(set(a) ^ set(b))
            child = common_ + list(rng.choice(rest, K - len(common_), replace=False)) if K > len(common_) else common_[:K]
            if rng.random() < c["ga_mutation"]:
                out = [v for v in range(n) if v not in child]
                child[rng.integers(K)] = int(rng.choice(out))
            new.append([int(v) for v in child])
        pop = new
        fit = np.array([team_value(C, t) for t in pop]); ctr.n += P
    return pop[int(np.argmax(fit))]


METHODS = {
    "random": m_random,
    "greedy": m_greedy,
    "multistart_greedy": m_multistart_greedy,
    "local_search_1swap": m_local_search,
    "simulated_annealing": m_sa,
    "tabu_search": m_tabu,
    "genetic_algorithm": m_ga,
}


def run_all(cfg, scenarios, Ks, exact):
    rows = []
    seeds = cfg["classical"]["seeds"]
    for s in scenarios:
        C, ids, *_ = get_scenario(cfg, s)
        for K in Ks:
            Fopt = float(exact.loc[(exact.scenario == s) & (exact.K == K), "F_opt"].iloc[0])
            for mname, fn in METHODS.items():
                nseeds = 1 if mname == "greedy" else seeds
                for sd in range(nseeds):
                    rng = np.random.default_rng([cfg["master_seed"], K, sd, zlib.crc32(mname.encode()) % 100_000, zlib.crc32(s.encode()) % 100_000])
                    ctr = Counter()
                    t0 = time.perf_counter()
                    team = fn(C, K, rng, cfg, ctr)
                    dt = time.perf_counter() - t0
                    f = team_value(C, team)
                    rows.append({"scenario": s, "K": K, "method": mname, "seed": sd, "F": f,
                                 "feasible": is_feasible(team, K), "F_opt": Fopt,
                                 "gap_rel": (Fopt - f) / Fopt, "hit_opt": bool(np.isclose(f, Fopt)),
                                 "evaluations": ctr.n, "runtime_s": dt,
                                 "team_idx": " ".join(map(str, sorted(team))), "team": team_label(team, ids)})
            log(cfg, "classical", f"{s} K={K} done")
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby(["scenario", "K", "method"])
    out = g.agg(runs=("F", "size"), F_best=("F", "max"), F_mean=("F", "mean"), F_sd=("F", "std"),
                F_opt=("F_opt", "first"), gap_mean=("gap_rel", "mean"), gap_best=("gap_rel", "min"),
                hit_rate=("hit_opt", "mean"), feasible_rate=("feasible", "mean"),
                evals_mean=("evaluations", "mean"), runtime_mean_s=("runtime_s", "mean")).reset_index()
    stab = g["team_idx"].apply(lambda s: mean_pairwise_jaccard([tuple(map(int, t.split())) for t in s])).reset_index(name="team_stability_jaccard")
    out = out.merge(stab, on=["scenario", "K", "method"])
    out["F_sd"] = out["F_sd"].fillna(0.0)
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--K", nargs="*", type=int, default=None)
    args = p.parse_args()
    cfg = load_config(args)
    exact = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    scen = args.scenarios or scenario_names(cfg)
    Ks = args.K or cfg["K_values"]
    df = run_all(cfg, scen, Ks, exact)
    df.to_csv(out_path(cfg, "results", "classical_runs.csv"), index=False)
    summarise(df).to_csv(out_path(cfg, "results", "classical_summary.csv"), index=False)


if __name__ == "__main__":
    main()
