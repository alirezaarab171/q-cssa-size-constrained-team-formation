"""Step 8 - build, draw and export every QAOA circuit with Qiskit (single source: circuit_builders.py).

For every configuration the SAME QuantumCircuit is
  * drawn with QuantumCircuit.draw(output="mpl") (black lettering on light blue = cost, light red = mixer)
    -> complete circuit as vector PDF/SVG/EPS (and PNG when >= 300 dpi is possible), and as consecutive 300-dpi
    PNG parts, each a separate drawing of a consecutive instruction range (split only between instructions),
  * exported to OpenQASM 3 (qiskit.qasm3.dumps) and QPY, transpiled to the basis of config.circuits and
    exported again (OpenQASM 3 + OpenQASM 2 + QPY),
  * written as a gate-list JSON (every operation with qubits, angles and role) with gate counts and depth.
Validation of the exported artefacts is done by validate_circuits.py.

Configurations
  tutorial_x_4q, tutorial_xy_4q        4-qubit TUTORIAL examples (parametrised; illustrative weights, not study data)
  {sci,soc}_K5_p{1,2}_{x,xy_ring}      real 20-qubit circuits with the optimised angles of the runs
  sci_K5_p{1,2}_{x,xy_ring}_param      parametrised (symbolic gamma_k, beta_k) versions
  comb_a0.50_K5_p1_{x,xy_ring}         balanced combined scenario (supplementary)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from qiskit import qasm2, qasm3, qpy, transpile

from build_qubo import get_scenario
from circuit_builders import build_from_coefficients, counts_and_depth, gate_list
from common import base_parser, load_config, load_layer, log, out_path, pair_matrix, rel, write_json
from draw_qiskit_circuits import draw, draw_parts

# Tutorial circuits use ILLUSTRATIVE pair weights (not study data): the questionnaire ratings are restricted.
TUTORIAL_C = np.array([[0, 6, 3, 8], [6, 0, 5, 2], [3, 5, 0, 7], [8, 2, 7, 0]], dtype=float)
TUTORIAL_LAMBDA = 17.0          # > c_max * K = 8 * 2

MIXER_NAME = {"x": "X mixer (RX)", "xy_ring": "XY mixer (ring, RXX+RYY)"}


def export_circuit(cfg, qc, meta, name, header, params=None, draw_it=True):
    d = out_path(cfg, "circuits", name, "x").parent
    pre = d / name
    info = {"name": name, "meta": meta, "params": params}
    bound = not qc.parameters
    # ---------------- logical circuit
    with open(f"{pre}_logical.qpy", "wb") as f:
        qpy.dump(qc, f)
    Path(f"{pre}_logical.qasm3").write_text(qasm3.dumps(qc), encoding="utf-8")
    info["logical"] = counts_and_depth(qc)
    write_json(f"{pre}_logical_gates.json", {"meta": meta, "params": params, "parametrised": not bound,
                                              "counts": info["logical"], "ops": gate_list(qc)})
    if draw_it:
        files, size = draw(qc, f"{pre}_logical", header + " | logical circuit", meta["mixer"], logical=True,
                           formats=("pdf", "svg", "eps", "png"))
        info["logical_figure"] = {"complete_vector_files": [rel(f) for f, d_ in files if f and not d_],
                                  "complete_png": [rel(f) for f, d_ in files if f and d_],
                                  "notes": [d_ for f, d_ in files if not f], "size_in": size}
        if qc.num_qubits > 4:
            parts = draw_parts(qc, f"{pre}_logical", header + " | logical circuit", meta["mixer"], logical=True)
            info["logical_figure"]["png_parts_300dpi"] = [{**pt, "file": rel(pt["file"])} for pt in parts]
    # ---------------- transpiled circuit (bound circuits only)
    if bound:
        c = cfg["circuits"]
        tqc = transpile(qc, basis_gates=c["basis_gates"], optimization_level=c["optimization_level"],
                        seed_transpiler=c["seed_transpiler"])
        with open(f"{pre}_transpiled.qpy", "wb") as f:
            qpy.dump(tqc, f)
        Path(f"{pre}_transpiled.qasm3").write_text(qasm3.dumps(tqc), encoding="utf-8")
        Path(f"{pre}_transpiled.qasm2").write_text(qasm2.dumps(tqc), encoding="utf-8")
        info["transpiled"] = counts_and_depth(tqc)
        info["transpile_settings"] = {**c, "coupling_map": None,
                                      "note": "all-to-all connectivity; no hardware target, no noise model"}
        write_json(f"{pre}_transpiled_gates.json", {"meta": meta, "params": params, "counts": info["transpiled"],
                                                     "transpile_settings": info["transpile_settings"],
                                                     "ops": gate_list(tqc)})
        if draw_it:
            hdr_t = header + " | transpiled to " + ", ".join(c["basis_gates"])
            files, size = draw(tqc, f"{pre}_transpiled", hdr_t, meta["mixer"], logical=False, formats=("pdf", "svg", "png"))
            parts = draw_parts(tqc, f"{pre}_transpiled", hdr_t, meta["mixer"], logical=False)
            info["transpiled_figure"] = {"complete_vector_files": [rel(f) for f, d_ in files if f and not d_],
                                         "complete_png": [rel(f) for f, d_ in files if f and d_],
                                         "notes": [d_ for f, d_ in files if not f],
                                         "png_parts_300dpi": [{**pt, "file": rel(pt["file"])} for pt in parts],
                                         "size_in": size}
    write_json(f"{pre}_info.json", info)
    return info


def main():
    p = base_parser(__doc__)
    p.add_argument("--K", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None, help="subset of configuration names")
    p.add_argument("--no-draw", action="store_true")
    args = p.parse_args()
    cfg = load_config(args)
    K = args.K or cfg["qaoa"]["demo_K"]
    jobs = []
    # tutorials (parametrised, 4 qubits): ILLUSTRATIVE weights (TUTORIAL_C), not study data; K=2, lambda=17 > c_max*K
    Ct = TUTORIAL_C
    jobs.append(("tutorial_x_4q", Ct, 2, TUTORIAL_LAMBDA, 1, "x", None, "TUTORIAL EXAMPLE - NOT AN EXPERIMENTAL RESULT: 4 qubits, "
                 "illustrative weights (not study data), K=2, λ=17, p=1, X mixer, parametrised γ1, β1", "tutorial"))
    jobs.append(("tutorial_xy_4q", Ct, 2, TUTORIAL_LAMBDA, 1, "xy_ring", None, "TUTORIAL EXAMPLE - NOT AN EXPERIMENTAL RESULT: 4 qubits, "
                 "illustrative weights (not study data), K=2, p=1, XY mixer, Dicke |D^4_2>, parametrised γ1, β1", "tutorial"))
    for scen in ["sci", "soc", "comb_a0.50"]:
        C, ids, lam, *_ = get_scenario(cfg, scen)
        for mixer in ["x", "xy_ring"]:
            for depth in ([1, 2] if scen != "comb_a0.50" else [1]):
                pf = out_path(cfg, "results", "qaoa", "params", f"{scen}_K{K}_p{depth}_{mixer}_lam{lam:g}.json")
                if not pf.exists():
                    log(cfg, "make_circuits", f"skip {pf.name}: QAOA parameters not found (run run_qaoa.py first)")
                    continue
                prm = json.load(open(pf))
                name = f"{scen}_K{K}_p{depth}_{mixer}"
                hdr = (f"REAL CIRCUIT used in the experiments: {scen}, N={C.shape[0]}, K={K}, "
                       f"λ={'%g' % lam if mixer == 'x' else '0 (penalty vanishes in the weight-K subspace)'}, p={depth}, "
                       f"{MIXER_NAME[mixer]}, optimised angles (best of {prm.get('n_starts') or (cfg['qaoa']['sensitivity_starts'] if scen == 'comb_a0.50' else cfg['qaoa']['starts'])[depth]} starts)")
                jobs.append((name, C, K, lam, depth, mixer, prm, hdr, "optimised"))
                if scen == "sci":
                    jobs.append((name + "_param", C, K, lam, depth, mixer, None,
                                 f"PARAMETRISED SCHEMATIC (symbolic γ, β; not an experimental result): {scen}, N={C.shape[0]}, "
                                 f"K={K}, p={depth}, {MIXER_NAME[mixer]}", "parametrised"))
    index = []
    for name, C, Kj, lam, depth, mixer, prm, hdr, kind in jobs:
        if args.only and name not in args.only:
            continue
        if prm is None:
            qc, meta = build_from_coefficients(C, Kj, lam, depth, mixer)
        else:
            qc, meta = build_from_coefficients(C, Kj, lam, depth, mixer, prm["gammas_physical"], prm["betas"])
        meta["kind"] = kind
        meta["scenario_name"] = name
        info = export_circuit(cfg, qc, meta, name, hdr, params=prm, draw_it=not args.no_draw)
        index.append({"name": name, "kind": kind, "mixer": mixer, "p": depth, "K": Kj, "n_qubits": C.shape[0],
                      **{f"logical_{k}": v for k, v in info["logical"].items() if k != "count_ops"},
                      "logical_count_ops": json.dumps(info["logical"]["count_ops"]),
                      **({f"transpiled_{k}": v for k, v in info["transpiled"].items() if k != "count_ops"} if "transpiled" in info else {}),
                      "transpiled_count_ops": json.dumps(info["transpiled"]["count_ops"]) if "transpiled" in info else ""})
        log(cfg, "make_circuits", f"{name}: logical {info['logical']['count_ops']} depth={info['logical']['depth_without_measure']}"
                                  + (f"; transpiled {info['transpiled']['count_ops']} depth={info['transpiled']['depth_without_measure']}"
                                     if "transpiled" in info else ""))
    import pandas as pd
    if index:
        old = out_path(cfg, "circuits", "circuits_index.csv")
        df = pd.DataFrame(index)
        if args.only and old.exists():
            prev = pd.read_csv(old)
            df = pd.concat([prev[~prev.name.isin(df.name)], df], ignore_index=True)
        df.to_csv(old, index=False)


if __name__ == "__main__":
    main()
