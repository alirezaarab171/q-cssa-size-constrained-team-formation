"""Qiskit circuit builders - the SINGLE source of every QAOA circuit used in the paper.

The same `QuantumCircuit` object returned here is
  * drawn with QuantumCircuit.draw(output="mpl")                       (draw_qiskit_circuits.py)
  * simulated with qiskit.quantum_info.Statevector / qiskit-aer        (validate_circuits.py, tests)
  * transpiled, counted and exported to OpenQASM 3 / OpenQASM 2 / QPY  (make_circuits.py)
  * converted to the gate-list JSON that the independent NumPy executor runs (gate_list(), qaoa_core)

Conventions (identical in code, tests and paper)
  RZ(t)  = exp(-i t Z/2),  RZZ(t) = exp(-i t Z⊗Z/2),  RX(t) = exp(-i t X/2),
  RXX(t) = exp(-i t X⊗X/2), RYY(t) = exp(-i t Y⊗Y/2)          (qiskit.circuit.library definitions)
  x_i -> (I - Z_i)/2;  qubit i <-> variable x_i <-> respondent P(i+1); Qiskit is little-endian, so in a
  measured bitstring the RIGHTMOST character is qubit 0.
  H_C = theta0 I + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j  (from the QUBO, build_qubo.to_ising)
  U_C(gamma) = exp(-i gamma H_C) = e^{-i gamma theta0} prod_i RZ(2 gamma h_i) prod_{i<j} RZZ(2 gamma J_ij)
  X mixer   U_M(beta) = exp(-i beta sum_i X_i) = prod_i RX(2 beta)
  XY mixer  U_M(beta) = prod_{(i,j) in ring order} exp(-i beta (X_i X_j + Y_i Y_j)/2)
                      = prod_{(i,j)} RXX(beta) RYY(beta)    (X_iX_j and Y_iY_j commute on the same pair)
            The ring pairs are applied as all even pairs (0,1),(2,3),... then all odd pairs (1,2),...,(n-1,0).
            Terms of different pairs that share a qubit do NOT commute, so this is a first-order
            product formula (one parity-ordered "Trotter" step per layer) and not exp(-i beta H_XY) of the
            full ring Hamiltonian; it is used as the mixer by definition (Wang et al. 2020).
  Dicke state |D^n_K> = C(n,K)^{-1/2} sum_{|x|=K} |x>, prepared deterministically with the
            split-and-cyclic-shift construction of Baertschi & Eidenbenz (2019) using only X, CX and CRY
            gates (each doubly-controlled RY is decomposed exactly into 3 CRY + 2 CX).
"""
from __future__ import annotations

from math import acos, sqrt

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import ParameterVector

from build_qubo import objective_coeffs, qubo_coeffs, to_ising

# role of every operation, used for colouring and for the gate-list JSON
ROLE_BY_NAME = {"h": "init", "x": "init", "cx": "init", "cry": "init",
                "rz": "cost", "rzz": "cost",
                "rx": "mixer", "rxx": "mixer", "ryy": "mixer",
                "measure": "measure", "barrier": "barrier"}


# ----------------------------------------------------------------------------- Dicke state
def _ccry(qc, theta, c1, c2, t):
    """Exact decomposition of the doubly-controlled RY(theta):
    CRY(t/2)[c2->t] CX[c1->c2] CRY(-t/2)[c2->t] CX[c1->c2] CRY(t/2)[c1->t]."""
    qc.cry(theta / 2, c2, t)
    qc.cx(c1, c2)
    qc.cry(-theta / 2, c2, t)
    qc.cx(c1, c2)
    qc.cry(theta / 2, c1, t)


def _scs(qc, m, k, off=0):
    """Split-and-cyclic-shift unitary SCS_{m,k} on (1-based) qubits m-k..m of the paper,
    mapped to Qiskit qubits off + (j - 1)."""
    q = lambda j: off + j - 1
    qc.cx(q(m - 1), q(m))
    qc.cry(2 * acos(sqrt(1 / m)), q(m), q(m - 1))
    qc.cx(q(m - 1), q(m))
    for l in range(2, k + 1):
        qc.cx(q(m - l), q(m))
        _ccry(qc, 2 * acos(sqrt(l / m)), q(m), q(m - l + 1), q(m - l))
        qc.cx(q(m - l), q(m))


def append_dicke_state(qc, n, k, off=0):
    """Append the deterministic preparation of |D^n_k> (from |0...0>) on qubits off..off+n-1."""
    if not 0 <= k <= n:
        raise ValueError("0 <= k <= n required")
    if k == 0:
        return qc
    for j in range(n - k + 1, n + 1):          # |0^{n-k} 1^k>
        qc.x(off + j - 1)
    for m in range(n, k, -1):                   # U_{n,k} = prod SCS_{m,k} (m = n..k+1) then SCS_{m,m-1}
        _scs(qc, m, k, off)
    for m in range(k, 1, -1):
        _scs(qc, m, m - 1, off)
    return qc


def dicke_state_circuit(n, k):
    qc = QuantumCircuit(n, name=f"Dicke_{n}_{k}")
    return append_dicke_state(qc, n, k)


# ----------------------------------------------------------------------------- helpers
def ring_pairs(n):
    """Parity-ordered ring: even pairs then odd pairs (same order as qaoa_core.ring_pairs)."""
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, (i + 1) % n) for i in range(1, n, 2)]
    return even + odd


def zz_pair_order(n):
    """Order of the commuting RZZ gates inside one cost layer. All RZZ gates are diagonal and commute, so the
    order does not change the unitary (verified in the tests). We use the circle method of a round-robin
    schedule: n-1 rounds of n/2 disjoint pairs, which gives the minimum depth (n-1 = 19 for N = 20) of the
    RZZ block on an all-to-all device."""
    pairs = []
    m = n if n % 2 == 0 else n + 1
    ring = list(range(m))
    for _ in range(m - 1):
        for a in range(m // 2):
            i, j = ring[a], ring[m - 1 - a]
            if i < n and j < n:
                pairs.append((min(i, j), max(i, j)))
        ring = [ring[0]] + [ring[-1]] + ring[1:-1]
    assert len(set(pairs)) == n * (n - 1) // 2
    return pairs


def ising_terms(C, K, lam, mixer):
    """(offset, h, J) of the cost Hamiltonian used in the circuit.
    X mixer: penalty QUBO with lambda; XY mixer: penalty-free objective (lambda = 0), because the XY
    evolution never leaves the weight-K subspace where the penalty vanishes identically."""
    if mixer == "x":
        c0, q, Qp = qubo_coeffs(C, K, lam)
    else:
        c0, q, Qp = objective_coeffs(C)
    return to_ising(c0, q, Qp)


# ----------------------------------------------------------------------------- QAOA circuits
def _cost_layer(qc, h, J, g, layer, pair_order):
    n = len(h)
    qc.barrier(label=f"U_C(γ{layer})")
    for i in range(n):
        qc.rz(2 * g * float(h[i]), i)
    for i, j in pair_order:
        if J[i, j] != 0:
            qc.rzz(2 * g * float(J[i, j]), i, j)


def build_qaoa_x_circuit(h, J, gammas, betas, measure=True, name=None):
    """Standard QAOA with H on every qubit and the X (RX) mixer.
    gammas/betas: floats (physical angles) or Parameters/ParameterExpressions (parametrised version)."""
    n = len(h)
    qr, cr = QuantumRegister(n, "q"), ClassicalRegister(n, "c")
    qc = QuantumCircuit(qr, cr, name=name or f"QAOA_X_p{len(gammas)}")
    qc.h(range(n))
    order = zz_pair_order(n)
    for layer, (g, b) in enumerate(zip(gammas, betas), start=1):
        _cost_layer(qc, h, J, g, layer, order)
        qc.barrier(label=f"U_M(β{layer})")
        for i in range(n):
            qc.rx(2 * b, i)
    if measure:
        qc.barrier(label="measure")
        qc.measure(range(n), range(n))
    return qc


def build_qaoa_xy_circuit(h, J, K, gammas, betas, measure=True, name=None):
    """Constraint-preserving QAOA: Dicke-state preparation (real gates) + cost + parity-ordered ring XY mixer."""
    n = len(h)
    qr, cr = QuantumRegister(n, "q"), ClassicalRegister(n, "c")
    qc = QuantumCircuit(qr, cr, name=name or f"QAOA_XY_p{len(gammas)}")
    append_dicke_state(qc, n, K)
    order = zz_pair_order(n)
    for layer, (g, b) in enumerate(zip(gammas, betas), start=1):
        _cost_layer(qc, h, J, g, layer, order)
        qc.barrier(label=f"U_M(β{layer})")
        for i, j in ring_pairs(n):
            qc.rxx(b, i, j)
            qc.ryy(b, i, j)
    if measure:
        qc.barrier(label="measure")
        qc.measure(range(n), range(n))
    return qc


def build_from_coefficients(C, K, lam, p, mixer, gammas=None, betas=None, measure=True):
    """Build the bound circuit (if angles are given) or the parametrised one (gamma_k, beta_k symbols)."""
    offset, h, J = ising_terms(C, K, lam, mixer)
    if gammas is None:
        gammas, betas = list(ParameterVector("γ", p)), list(ParameterVector("β", p))
    else:
        gammas, betas = [float(g) for g in gammas[:p]], [float(b) for b in betas[:p]]
    if mixer == "x":
        qc = build_qaoa_x_circuit(h, J, gammas, betas, measure=measure)
    elif mixer == "xy_ring":
        qc = build_qaoa_xy_circuit(h, J, K, gammas, betas, measure=measure)
    else:
        raise ValueError(mixer)
    meta = {"n": len(h), "K": K, "lambda_in_circuit": (lam if mixer == "x" else 0.0), "p": p, "mixer": mixer,
            "ising_offset": float(offset), "h": [float(v) for v in h],
            "J_upper": [[i, j, float(J[i, j])] for i in range(len(h)) for j in range(i + 1, len(h))],
            "qubit_order": "qubit i = variable x_i = respondent P(i+1); bitstrings little-endian (rightmost = qubit 0)",
            "initial_state": "H on every qubit (|+>^N)" if mixer == "x" else f"Dicke state |D^{len(h)}_{K}> (Baertschi-Eidenbenz, X/CX/CRY gates)",
            "mixer_definition": ("RX(2 beta) on every qubit" if mixer == "x" else
                                 "parity-ordered ring XY mixer: RXX(beta) RYY(beta) on even pairs, then odd pairs "
                                 "(first-order product formula of the ring XY Hamiltonian)")}
    return qc, meta


# ----------------------------------------------------------------------------- gate list
def gate_list(qc):
    """Machine-readable list of every operation of `qc` (exactly what is drawn, simulated and exported)."""
    ops = []
    for k, ins in enumerate(qc.data):
        op = ins.operation
        params = []
        for prm in op.params:
            try:
                params.append(float(prm))
            except TypeError:
                params.append(str(prm))
        d = {"index": k, "name": op.name, "qubits": [qc.find_bit(q).index for q in ins.qubits],
             "clbits": [qc.find_bit(c).index for c in ins.clbits], "params": params,
             "role": ROLE_BY_NAME.get(op.name, "other")}
        if op.name == "barrier" and getattr(op, "label", None):
            d["label"] = op.label
        ops.append(d)
    return ops


def counts_and_depth(qc):
    ops = dict(qc.count_ops())
    no_meas = qc.remove_final_measurements(inplace=False)
    ops_nb = {k: v for k, v in ops.items() if k not in ("barrier",)}
    return {"count_ops": {k: int(v) for k, v in ops.items()},
            "n_gates_excluding_barriers_and_measure": int(sum(v for k, v in ops_nb.items() if k != "measure")),
            "n_two_qubit_gates": int(sum(1 for ins in qc.data if ins.operation.name != "barrier"
                                         and len(ins.qubits) == 2)),
            "depth_including_measure": int(qc.depth(lambda ins: ins.operation.name != "barrier")),
            "depth_without_measure": int(no_meas.depth(lambda ins: ins.operation.name != "barrier"))}
