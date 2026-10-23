"""Step 8b - validate every exported real circuit (executed for the paper; results in outputs/circuits/validation*).

For each optimised 20-qubit circuit written by make_circuits.py:
  V1  Qiskit Statevector of the logical circuit  vs  fast NumPy simulator used in the optimisation
  V2  independent NumPy executor of the gate-list JSON  vs  Qiskit Statevector
  V3  transpiled circuit (QPY reloaded)  vs  logical circuit
  (reference state: qiskit.quantum_info.Statevector of the logical circuit; the transpiled and re-imported
   circuits are evaluated with the qiskit-aer statevector simulator in double precision)
  V4  OpenQASM 3 round trip (qasm3.loads of the exported file) for logical and transpiled circuits,
      OpenQASM 2 round trip (qasm2.loads) for the transpiled circuit, and a scan of every instruction name:
      only standard-library gates or gates DEFINED in the file are allowed (no 'dicke_prep' or other macro)
  V5  normalisation: ||psi|| = 1 and sum of probabilities = 1 (tolerance 1e-9); fidelities in [0, 1]
  V6  Hamming weight: XY circuits have zero probability outside |x| = K (exact statevector, all 2^20 states)
  V7  energy: <H_C> and P(|x|=K) from the Qiskit state equal the values of the fast simulator
  V8  Aer shot simulation of the transpiled circuit (4096 shots, recorded seed): bitstrings mapped to teams
      with the little-endian rule; feasible-shot rate within 4.5 binomial standard errors of P(|x|=K);
      every reported team re-scored with the shared objective
Fidelities are computed with normalised vectors (common.state_fidelity).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from qiskit import qasm2, qasm3, qpy
from qiskit.quantum_info import Statevector

from build_qubo import get_scenario, qubo_coeffs
from common import (FIDELITY_TOL, base_parser, load_config, log, out_path, rel, state_fidelity,
                    team_from_bitstring, team_value, write_json)
from qaoa_core import QAOASimulator, basis_bits, execute_gate_list

QASM3_STD = {"p", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cy", "cz", "cp", "crx",
             "cry", "crz", "ch", "swap", "ccx", "cswap", "cu", "CX", "phase", "cphase", "id", "u1", "u2", "u3", "U",
             "measure", "barrier", "reset", "gphase"}


def qasm_instruction_scan(text):
    defined = set(re.findall(r"^\s*gate\s+([A-Za-z_][\w]*)", text, flags=re.M))
    used = set()
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("//", "OPENQASM", "include", "qubit", "bit", "qreg", "creg", "gate", "}", "{")):
            continue
        m = re.match(r"([A-Za-z_][\w]*)", s)
        if m and not re.match(r"\w+\s*\[?\d*\]?\s*=\s*measure", s):
            used.add(m.group(1))
        if "measure" in s:
            used.add("measure")
    used -= {"c", "q", "meas"}
    undefined = sorted(u for u in used if u not in QASM3_STD and u not in defined and u not in {"qelib1"})
    return {"defined_gates": sorted(defined), "used_instructions": sorted(used), "undefined": undefined,
            "contains_dicke_macro": "dicke" in text.lower().replace("dicke state", "")}


def no_measure(qc):
    return qc.remove_final_measurements(inplace=False)


_AER = None


def sv_aer(qc):
    """Statevector with qiskit-aer (C++), used for the large transpiled / re-imported circuits.
    The reference state of the logical circuit is computed with qiskit.quantum_info.Statevector."""
    global _AER
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    if _AER is None:
        _AER = AerSimulator(method="statevector", precision="double")
    q2 = no_measure(qc)
    q2.save_statevector()
    return np.asarray(_AER.run(transpile(q2, _AER, optimization_level=0)).result().get_statevector())


def validate(cfg, name, X):
    d = out_path(cfg, "circuits", name, "x").parent
    pre = d / name
    info = json.load(open(f"{pre}_info.json"))
    meta, prm = info["meta"], info["params"]
    scen = prm["scenario"]
    K, p, mixer = meta["K"], meta["p"], meta["mixer"]
    C, ids, *_ = get_scenario(cfg, scen)
    n = C.shape[0]
    res = {"name": name, "scenario": scen, "K": K, "p": p, "mixer": mixer, "checks": {}}
    ck = res["checks"]
    t0 = time.perf_counter()
    with open(f"{pre}_logical.qpy", "rb") as f:
        qc = qpy.load(f)[0]
    with open(f"{pre}_transpiled.qpy", "rb") as f:
        tqc = qpy.load(f)[0]
    sv = Statevector(no_measure(qc)).data
    # V1 fast simulator (state used to compute every reported QAOA number)
    c0, q, Qp = qubo_coeffs(C, K, prm["lambda"])
    sim = QAOASimulator(c0, q, Qp, K, mixer=mixer, C=C, X=X)
    psi_fast = sim.state(prm["gammas_tilde"][:p], prm["betas"][:p])
    ck["V1_fidelity_qiskit_vs_fast_simulator"] = state_fidelity(sv, psi_fast)
    # V2 independent NumPy executor of the gate-list JSON
    gl = json.load(open(f"{pre}_logical_gates.json"))["ops"]
    psi_np = execute_gate_list(gl, n)
    ck["V2_fidelity_gatelist_numpy_vs_qiskit"] = state_fidelity(psi_np, sv)
    # V3 transpiled vs logical
    svt = sv_aer(tqc)
    ck["V3_fidelity_transpiled_vs_logical"] = state_fidelity(svt, sv)
    # V4 OpenQASM round trips + instruction scan
    t3 = Path(f"{pre}_logical.qasm3").read_text()
    t3t = Path(f"{pre}_transpiled.qasm3").read_text()
    t2t = Path(f"{pre}_transpiled.qasm2").read_text()
    ck["V4_qasm3_logical_roundtrip_fidelity"] = state_fidelity(sv_aer(qasm3.loads(t3)), sv)
    ck["V4_qasm3_transpiled_roundtrip_fidelity"] = state_fidelity(sv_aer(qasm3.loads(t3t)), sv)
    ck["V4_qasm2_transpiled_roundtrip_fidelity"] = state_fidelity(sv_aer(
        qasm2.loads(t2t, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)), sv)   # Qiskit qelib1 (sx)
    scan = {"logical_qasm3": qasm_instruction_scan(t3), "transpiled_qasm3": qasm_instruction_scan(t3t)}
    res["qasm_scan"] = scan
    ck["V4_no_undefined_instruction"] = all(not s["undefined"] and not s["contains_dicke_macro"] for s in scan.values())
    # V5 normalisation
    probs = np.abs(sv) ** 2
    ck["V5_norm_minus_1"] = float(abs(probs.sum() - 1))
    ck["V5_normalised"] = bool(abs(probs.sum() - 1) < 1e-9)
    # V6 Hamming weight
    w = np.asarray(sim.weight)
    p_out = float(probs[w != K].sum())
    ck["V6_probability_outside_weight_K"] = p_out
    if mixer == "xy_ring":
        ck["V6_weight_preserved"] = bool(p_out < 1e-10)
    # V7 energy and feasibility from the Qiskit state
    pf_q = float(probs[w == K].sum())
    ck["V7_p_feasible_qiskit"] = pf_q
    ck["V7_p_feasible_fast_simulator"] = float(prm["p_feasible_exact"])
    ck["V7_p_feasible_agree"] = bool(abs(pf_q - prm["p_feasible_exact"]) < 1e-5)
    Et_q = float(probs @ sim.Et)
    ck["V7_expectation_Htilde_qiskit"] = Et_q
    ck["V7_expectation_Htilde_reported"] = float(prm["exp_H_tilde"])
    ck["V7_expectation_agree"] = bool(abs(Et_q - prm["exp_H_tilde"]) < 1e-4)
    # V8 Aer shots on the transpiled circuit
    from qiskit_aer import AerSimulator
    seed = int(cfg["master_seed"]) + 77
    aer = AerSimulator(method="statevector", seed_simulator=seed)
    counts = aer.run(tqc, shots=cfg["qaoa"]["shots"]).result().get_counts()
    shots = sum(counts.values())
    feas = {b: c for b, c in counts.items() if len(team_from_bitstring(b)) == K}
    nf = sum(feas.values())
    se = np.sqrt(max(pf_q * (1 - pf_q), 1e-12) / shots)
    ck["V8_aer_shots"] = shots
    ck["V8_aer_feasible_rate"] = nf / shots
    ck["V8_aer_feasible_rate_consistent"] = bool(abs(nf / shots - pf_q) <= 4.5 * se + 1e-12)
    best = max(feas, key=lambda b: team_value(C, team_from_bitstring(b))) if feas else None
    if best:
        t = team_from_bitstring(best)
        ck["V8_best_shot_team"] = " ".join(f"P{i + 1:02d}" for i in t)
        ck["V8_best_shot_F_rescored"] = team_value(C, t)
    res["aer_seed"] = seed
    f_ok = all(0.0 <= v <= 1.0 for k, v in ck.items() if "fidelity" in k)
    ck["fidelities_in_unit_interval"] = f_ok
    ck["all_fidelities_ge_1_minus_1e-5"] = all(v >= 1 - 1e-5 for k, v in ck.items() if "fidelity" in k)
    res["fidelity_tolerance_for_clipping"] = FIDELITY_TOL
    res["status"] = "PASS" if (f_ok and ck["all_fidelities_ge_1_minus_1e-5"] and ck["V4_no_undefined_instruction"]
                               and ck["V5_normalised"] and ck["V7_p_feasible_agree"] and ck["V7_expectation_agree"]
                               and ck["V8_aer_feasible_rate_consistent"]
                               and ck.get("V6_weight_preserved", True)) else "FAIL"
    res["validation_seconds_internal"] = time.perf_counter() - t0
    write_json(f"{pre}_validation.json", res)
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()
    cfg = load_config(args)
    names = sorted(json.load(open(f))["name"] for f in out_path(cfg, "circuits", "x").parent.glob("*/*_info.json")
                   if json.load(open(f))["meta"].get("kind") == "optimised")
    if args.only:
        names = [n for n in names if n in args.only]
    X = basis_bits(20).astype(np.float32)
    rows = []
    for nm in names:
        r = validate(cfg, nm, X)
        flat = {"name": nm, "status": r["status"], **{k: v for k, v in r["checks"].items() if not isinstance(v, (dict, list))}}
        rows.append(flat)
        log(cfg, "validate_circuits", f"{nm}: {r['status']} " + json.dumps({k: v for k, v in r['checks'].items() if 'fidelity' in k}))
    import pandas as pd
    df = pd.DataFrame(rows)
    outp = out_path(cfg, "circuits", "validation_summary.csv")
    if args.only and outp.exists():
        prev = pd.read_csv(outp)
        df = pd.concat([prev[~prev.name.isin(df.name)], df], ignore_index=True)
    df.to_csv(outp, index=False)
    if (df.status != "PASS").any():
        raise SystemExit("circuit validation FAILED - see outputs/circuits/validation_summary.csv")


if __name__ == "__main__":
    main()
