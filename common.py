"""Shared helpers: configuration, paths, objective functions, logging of environment.

Every algorithm in this project (exact, classical, QAOA) scores a team with the
SAME function `team_value(C, team)` defined here, so all comparisons use one
objective and one feasibility rule (|team| == K).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- config
def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "config.yaml"), help="YAML config file")
    p.add_argument("--data", default=None, help="override path to the raw questionnaire CSV")
    p.add_argument("--out", default=None, help="override output directory")
    return p


def load_config(args=None) -> dict:
    cfg_path = Path(getattr(args, "config", None) or ROOT / "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = cfg_path.resolve().parent
    data = getattr(args, "data", None) or cfg["data_path"]
    # --out wins; otherwise the environment variable QUBO_QAOA_OUTPUT_DIR (used by clean_folder_check.sh to run the
    # tests on the outputs of a separate clean run); otherwise output_dir of config.yaml
    out = getattr(args, "out", None) or os.environ.get("QUBO_QAOA_OUTPUT_DIR") or cfg["output_dir"]
    cfg["data_path"] = str((base / data).resolve()) if not os.path.isabs(data) else data
    cfg["output_dir"] = str((base / out).resolve()) if not os.path.isabs(out) else out
    for sub in ["tables", "figures", "circuits", "logs", "audit", "networks", "qubo", "results"]:
        Path(cfg["output_dir"], sub).mkdir(parents=True, exist_ok=True)
    return cfg


def out_path(cfg: dict, *parts) -> Path:
    p = Path(cfg["output_dir"], *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- environment
def env_info() -> dict:
    import matplotlib
    import scipy

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "optimisation_simulator": "numpy statevector (qaoa_core.QAOASimulator, Qiskit gate conventions)",
    }
    for mod in ["qiskit", "qiskit_aer", "qiskit_qasm3_import"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover - recorded honestly
            info[mod] = "NOT INSTALLED"
    return info


def rel(path) -> str:
    """Path relative to the project folder (never write machine-specific absolute paths into reports)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


# --------------------------------------------------------------------------- states
FIDELITY_TOL = 1e-6   # documented tolerance for floating-point round-off (complex64 simulator)


def state_fidelity(psi, phi, tol: float = FIDELITY_TOL) -> float:
    """|<psi|phi>|^2 / (<psi|psi><phi|phi>) for (possibly unnormalised) state vectors.

    The value is mathematically in [0, 1]. Round-off can push it outside by a tiny amount; values within
    `tol` of the interval are clipped, anything further outside raises (it would indicate a bug)."""
    psi = np.asarray(psi, dtype=np.complex128)
    phi = np.asarray(phi, dtype=np.complex128)
    num = abs(np.vdot(psi, phi)) ** 2
    den = float(np.vdot(psi, psi).real * np.vdot(phi, phi).real)
    if den <= 0:
        raise ValueError("zero state vector")
    f = num / den
    if f > 1 + tol or f < -tol:
        raise ValueError(f"fidelity {f!r} outside [0,1] beyond tolerance {tol}")
    return float(min(1.0, max(0.0, f)))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def log(cfg: dict, name: str, msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(out_path(cfg, "logs", f"{name}.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------- networks
def load_layer(cfg: dict, layer: str, kind: str = "20") -> tuple[np.ndarray, list[str]]:
    """Load a directed weight matrix W (rows = rater, cols = target) written by build_networks."""
    df = pd.read_csv(out_path(cfg, "networks", f"W_{layer}_{kind}.csv"), index_col=0)
    return df.values.astype(float), list(df.index)


def pair_matrix(W: np.ndarray) -> np.ndarray:
    """c_ij = W_ij + W_ji with zero diagonal (symmetric)."""
    C = W + W.T
    np.fill_diagonal(C, 0.0)
    return C


def normalise_minmax(W: np.ndarray, lo: float = 1.0, hi: float = 5.0) -> np.ndarray:
    """Scale-anchored min-max: (w - 1)/4 maps the questionnaire scale 1..5 to 0..1."""
    Z = (W - lo) / (hi - lo)
    np.fill_diagonal(Z, 0.0)
    return Z


# --------------------------------------------------------------------------- objective
def team_value(C: np.ndarray, team) -> float:
    """F(team) = sum_{i<j in team} c_ij  (== sum of directed ratings inside the team)."""
    t = np.asarray(sorted(team), dtype=int)
    if t.size < 2:
        return 0.0
    sub = C[np.ix_(t, t)]
    return float(sub.sum() / 2.0)


def team_value_directed(W: np.ndarray, team) -> float:
    t = np.asarray(sorted(team), dtype=int)
    sub = W[np.ix_(t, t)].copy()
    np.fill_diagonal(sub, 0.0)
    return float(sub.sum())


def is_feasible(team, K: int) -> bool:
    return len(set(team)) == K


def team_from_bitstring(bitstring: str):
    """Qiskit count keys are little-endian: the RIGHTMOST character is qubit 0 (= variable x_0)."""
    return [i for i, ch in enumerate(reversed(bitstring)) if ch == "1"]


def team_from_index(index: int, n: int):
    """Basis-state index -> selected variables (bit i of the index = x_i = qubit i)."""
    return [i for i in range(n) if (index >> i) & 1]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mean_pairwise_jaccard(teams) -> float:
    teams = [tuple(sorted(t)) for t in teams]
    if len(teams) < 2:
        return 1.0
    vals = [jaccard(a, b) for a, b in combinations(teams, 2)]
    return float(np.mean(vals))


def team_label(team, names) -> str:
    return " ".join(names[i] for i in sorted(team))


def parse_lambda(spec, K: int) -> float:
    if isinstance(spec, (int, float)):
        return float(spec)
    s = str(spec).replace(" ", "")
    if s.endswith("K+1"):
        return float(s[:-3]) * K + 1.0
    if s.endswith("K"):
        return float(s[:-1]) * K
    return float(s)
