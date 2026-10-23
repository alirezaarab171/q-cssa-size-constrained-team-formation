"""Step 3 - QUBO coefficients (and Ising/Hamiltonian form) for every layer/scenario and K.

Energy (minimisation):
    E(x) = - sum_{i<j} c_ij x_i x_j + lambda * (sum_i x_i - K)^2
Polynomial convention (stored in the CSV files):
    E(x) = c0 + sum_i q_i x_i + sum_{i<j} q_ij x_i x_j
    c0 = lambda K^2,  q_i = lambda (1 - 2K),  q_ij = 2 lambda - c_ij
Symmetric-matrix convention:  E(x) = x^T Q x + c0  with  Q_ii = q_i,  Q_ij = Q_ji = q_ij / 2.
Ising convention (x_i -> (I - Z_i)/2, Z|0> = +|0>, qubit i <-> bit i, little-endian as in Qiskit):
    H_C = offset I + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j
    J_ij = q_ij / 4,  h_i = -q_i/2 - sum_{j != i} q_ij / 4,
    offset = c0 + sum_i q_i / 2 + sum_{i<j} q_ij / 4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (base_parser, load_config, load_layer, log, normalise_minmax, out_path,
                    pair_matrix, parse_lambda, write_json)

CONVENTION = ("polynomial: E = c0 + sum_i q_i x_i + sum_{i<j} q_ij x_i x_j ; "
              "matrix: E = x^T Q x + c0 with Q_ii=q_i, Q_ij=Q_ji=q_ij/2 ; "
              "ising: x_i=(1-z_i)/2, H = offset + sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j")


# ----------------------------------------------------------------------------- core maths
def qubo_coeffs(C: np.ndarray, K: int, lam: float):
    n = C.shape[0]
    c0 = lam * K * K
    q = np.full(n, lam * (1 - 2 * K), dtype=float)
    Qp = np.triu(2 * lam - C, 1)          # q_ij for i<j, zeros elsewhere
    return c0, q, Qp


def qubo_matrix(q, Qp):
    Q = np.diag(q).astype(float)
    Q += (Qp + Qp.T) / 2.0
    return Q


def energy_poly(x, c0, q, Qp):
    x = np.asarray(x, float)
    return float(c0 + q @ x + x @ Qp @ x)


def energy_direct(x, C, K, lam):
    x = np.asarray(x, float)
    F = 0.5 * x @ C @ x
    return float(-F + lam * (x.sum() - K) ** 2)


def to_ising(c0, q, Qp):
    n = q.size
    J = Qp / 4.0
    Jsym = J + J.T
    h = -q / 2.0 - Jsym.sum(1)
    offset = c0 + q.sum() / 2.0 + Qp.sum() / 4.0
    return offset, h, J


def ising_energy_z(z, offset, h, J):
    z = np.asarray(z, float)
    return float(offset + h @ z + z @ J @ z)


def objective_coeffs(C: np.ndarray):
    """Penalty-free coefficients (lambda = 0): E(x) = -F(x).  Used for the XY-mixer circuits, which only
    explore the weight-K subspace where the penalty term (sum x - K)^2 is identically zero, so the cost
    operator restricted to that subspace is the same for every lambda."""
    return qubo_coeffs(C, 0, 0.0)


def lambda_lower_bound(cmax: float, K: int) -> float:
    """Sufficient condition derived in the paper: lambda > cmax*K (cmax = max pair weight).
    For c_ij > 0 under-full teams are never optimal; one extra member gains at most cmax*K."""
    return cmax * K


# ----------------------------------------------------------------------------- scenarios
SCALE_NORM = 5.0   # raw c in [2,10] (span 8); normalised c in [0,2] -> factor 4 on span, we use the
                   # conservative ratio max_raw/max_norm = 10/2 = 5 to rescale lambda.


def scenario_names(cfg):
    names = ["sci", "soc", "rawsum"]
    names += [f"comb_a{a:.2f}" for a in cfg["combined"]["alphas"]]
    return names


def get_scenario(cfg, name: str, kind: str = "20"):
    """Return (C, person_ids, lambda_main, cmax_theoretical, description)."""
    Ws, ids = load_layer(cfg, "sci", kind)
    Wo, _ = load_layer(cfg, "soc", kind)
    lam = float(cfg["lambda_main"])
    if name == "sci":
        return pair_matrix(Ws), ids, lam, 10.0, "scientific layer, raw 1-5 ratings"
    if name == "soc":
        return pair_matrix(Wo), ids, lam, 10.0, "social layer, raw 1-5 ratings"
    if name == "rawsum":
        return pair_matrix(Ws) + pair_matrix(Wo), ids, 2 * lam, 20.0, "equal-weight raw sum (baseline only)"
    if name.startswith("comb_a"):
        a = float(name[6:])
        C = a * pair_matrix(normalise_minmax(Ws)) + (1 - a) * pair_matrix(normalise_minmax(Wo))
        np.fill_diagonal(C, 0.0)
        return C, ids, lam / SCALE_NORM, 2.0, f"alpha={a} * sci_norm + (1-alpha) * soc_norm, min-max (w-1)/4"
    raise ValueError(name)


def scenario_lambda(cfg, name, K, spec="main"):
    C, ids, lam_main, cmax, _ = get_scenario(cfg, name)
    if spec == "main":
        return lam_main
    scale = cmax / 10.0
    return parse_lambda(spec, K) * scale


# ----------------------------------------------------------------------------- writer
def write_qubo_files(cfg, scen, K, lam, C, ids):
    c0, q, Qp = qubo_coeffs(C, K, lam)
    offset, h, J = to_ising(c0, q, Qp)
    n = len(ids)
    rows = [{"scenario": scen, "K": K, "lambda": lam, "term": "const", "i": -1, "j": -1, "coef": c0}]
    rows += [{"scenario": scen, "K": K, "lambda": lam, "term": "linear", "i": i, "j": i, "coef": q[i]} for i in range(n)]
    rows += [{"scenario": scen, "K": K, "lambda": lam, "term": "quadratic", "i": i, "j": j, "coef": Qp[i, j]}
             for i in range(n) for j in range(i + 1, n)]
    tag = f"K{K}_lam{lam:g}"
    d = out_path(cfg, "qubo", scen, "x").parent
    df = pd.DataFrame(rows)
    df["convention"] = "polynomial"
    df.to_csv(d / f"qubo_{tag}.csv", index=False)
    pd.DataFrame(qubo_matrix(q, Qp), index=ids, columns=ids).to_csv(d / f"Qmatrix_{tag}.csv")
    irows = [{"term": "offset", "i": -1, "j": -1, "coef": offset}]
    irows += [{"term": "Z", "i": i, "j": i, "coef": h[i]} for i in range(n)]
    irows += [{"term": "ZZ", "i": i, "j": j, "coef": J[i, j]} for i in range(n) for j in range(i + 1, n)]
    pd.DataFrame(irows).to_csv(d / f"ising_{tag}.csv", index=False)
    return d / f"qubo_{tag}.csv"


def read_qubo_file(path):
    """Read a polynomial-convention QUBO CSV back into (c0, q, Qp, meta)."""
    df = pd.read_csv(path)
    n = int(df.loc[df.term == "linear", "i"].max()) + 1
    c0 = float(df.loc[df.term == "const", "coef"].iloc[0])
    q = np.zeros(n)
    for _, r in df[df.term == "linear"].iterrows():
        q[int(r.i)] = r.coef
    Qp = np.zeros((n, n))
    for _, r in df[df.term == "quadratic"].iterrows():
        Qp[int(r.i), int(r.j)] = r.coef
    meta = {"scenario": df.scenario.iloc[0], "K": int(df.K.iloc[0]), "lambda": float(df["lambda"].iloc[0])}
    return c0, q, Qp, meta


def main():
    p = base_parser(__doc__)
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--K", nargs="*", type=int, default=None)
    args = p.parse_args()
    cfg = load_config(args)
    scens = args.scenarios or scenario_names(cfg)
    Ks = args.K or cfg["K_values"]
    summary = []
    for s in scens:
        C, ids, lam_main, cmax, desc = get_scenario(cfg, s)
        for K in Ks:
            lams = [lam_main] + ([scenario_lambda(cfg, s, K, sp) for sp in cfg["lambda_sensitivity"]]
                                 if s in ("sci", "soc") else [])
            for lam in lams:
                f = write_qubo_files(cfg, s, K, lam, C, ids)
                summary.append({"scenario": s, "K": K, "lambda": lam, "lambda_bound_cmaxK": lambda_lower_bound(cmax, K),
                                "lambda_bound_cmax(N-1)": cmax * (len(ids) - 1), "valid": lam > lambda_lower_bound(cmax, K),
                                "file": str(f.relative_to(cfg["output_dir"])), "description": desc})
    pd.DataFrame(summary).to_csv(out_path(cfg, "tables", "qubo_index.csv"), index=False)
    # penalty bound re-computed for every scenario from its OWN pair weights
    lb = []
    for s in scens:
        C, ids, lam_main, cmax_theo, desc = get_scenario(cfg, s)
        cmax_obs = float(C[np.triu_indices(C.shape[0], 1)].max())
        cmin_obs = float(C[np.triu_indices(C.shape[0], 1)].min())
        for K in Ks:
            lb.append({"scenario": s, "K": K, "c_min_observed": cmin_obs, "c_max_observed": cmax_obs,
                       "c_max_theoretical": cmax_theo, "bound_observed_cmaxK": cmax_obs * K,
                       "bound_theoretical_cmaxK": cmax_theo * K, "lambda_main": lam_main,
                       "lambda_main_satisfies_bound": bool(lam_main > cmax_theo * K),
                       "nonnegative_weights": bool(cmin_obs >= 0)})
    pd.DataFrame(lb).to_csv(out_path(cfg, "tables", "lambda_bounds.csv"), index=False)
    write_json(out_path(cfg, "qubo", "CONVENTION.json"), {"convention": CONVENTION})
    log(cfg, "build_qubo", f"wrote {len(summary)} QUBO instances")


if __name__ == "__main__":
    main()
