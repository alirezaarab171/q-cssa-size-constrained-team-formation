"""QAOA building blocks shared by run_qaoa.py, draw_circuit.py and the tests.

Gate conventions follow the Qiskit documentation (qiskit.circuit.library):
    RZ(theta)  = exp(-i theta Z / 2)        = diag(e^{-i theta/2}, e^{+i theta/2})
    RZZ(theta) = exp(-i theta Z(x)Z / 2)
    RX(theta)  = exp(-i theta X / 2)
    qubit i <-> bit i of the basis-state index (little-endian, as in Qiskit).
Cost unitary   U_C(gamma) = exp(-i gamma H_C) = prod_i RZ(2 gamma h_i) prod_{i<j} RZZ(2 gamma J_ij)
               (up to the global phase exp(-i gamma * offset)).
X mixer        U_B(beta)  = exp(-i beta sum_i X_i) = prod_i RX(2 beta).
XY-ring mixer  (extension) U_XY(beta) = prod_{(i,j) in ring} exp(-i beta (X_iX_j + Y_iY_j)/2),
               applied to the Dicke state |D^n_K> so the Hamming weight K is conserved.

The Qiskit QuantumCircuit built by circuit_builders.py is the single source of every drawn, exported
and validated circuit. This module provides (i) the fast exact simulator used inside the optimiser and
(ii) an independent NumPy executor for the gate list exported from that Qiskit circuit
(`execute_gate_list`), so the two simulators can be compared gate by gate. The older intermediate
representation `build_qaoa_circuit` is kept only as an independent reference for the original unit tests;
it is never used to draw or export a circuit.

Internally the optimiser works with a normalised angle gamma_tilde on
H_tilde = (H_C - offset) / s, where s is the standard deviation of H_C in the initial state:
s = sqrt(sum h^2 + sum J^2) for |+>^n (X mixer) and s = std of E over the feasible states for the
Dicke state (XY mixer). The physical angle written into the circuit is
gamma = gamma_tilde / s.
"""
from __future__ import annotations

from math import comb

import numpy as np

from build_qubo import to_ising


# ----------------------------------------------------------------------------- basis helpers
def basis_bits(n):
    idx = np.arange(2 ** n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)


def z_values(n, i):
    idx = np.arange(2 ** n, dtype=np.int64)
    return 1 - 2 * ((idx >> i) & 1)


def energies_from_qubo(c0, q, Qp, X=None):
    """QUBO energy of every basis state (== eigenvalues of the diagonal H_C)."""
    n = q.size
    X = basis_bits(n).astype(np.float32) if X is None else X
    lin = X @ q.astype(np.float32)
    quad = np.einsum("bi,bi->b", X @ Qp.astype(np.float32), X, dtype=np.float64)
    return c0 + lin.astype(np.float64) + quad


def ising_diag(offset, h, J):
    n = h.size
    d = np.full(2 ** n, offset, dtype=float)
    Z = [z_values(n, i) for i in range(n)]
    for i in range(n):
        d += h[i] * Z[i]
        for j in range(i + 1, n):
            if J[i, j] != 0:
                d += J[i, j] * Z[i] * Z[j]
    return d


# ----------------------------------------------------------------------------- fast simulator
class QAOASimulator:
    def __init__(self, c0, q, Qp, K, mixer="x", C=None, X=None):
        self.n = q.size
        self.K = K
        self.mixer = mixer
        self.offset, self.h, self.J = to_ising(c0, q, Qp)
        self.scale = float(np.sqrt((self.h ** 2).sum() + (self.J ** 2).sum()))
        X = basis_bits(self.n).astype(np.float32) if X is None else X
        self.E = energies_from_qubo(c0, q, Qp, X)
        self.weight = X.sum(1).astype(np.int16)
        self.feasible = self.weight == K
        if mixer == "xy_ring":
            # initial state = uniform superposition of feasible states -> use the energy spread there.
            # Inside the weight-K subspace the penalty vanishes, so E = -F and the cost operator equals the
            # penalty-free Hamiltonian used in the XY circuits; its Ising constant theta0 is used as offset so
            # that <H_tilde> refers to exactly the Hamiltonian written into the circuit.
            self.scale = float(np.std(self.E[self.feasible]))
            if C is not None:
                from build_qubo import objective_coeffs
                self.offset, self.h, self.J = to_ising(*objective_coeffs(C))
        self.Et = (self.E - self.offset) / self.scale
        if C is not None:
            self.F = 0.5 * np.einsum("bi,bi->b", X @ C.astype(np.float32), X, dtype=np.float64)
        self.dtype = np.complex64
        if mixer == "xy_ring":
            # simulate inside the weight-K subspace (exact: the XY mixer and H_C preserve weight)
            self.sub = np.flatnonzero(self.feasible)
            self.Et_sub = self.Et[self.sub].astype(np.float32)
            pos = np.full(2 ** self.n, -1, dtype=np.int64)
            pos[self.sub] = np.arange(self.sub.size)
            self._pairs = ring_pairs(self.n)
            self._pidx = []
            for i, j in self._pairs:
                bi, bj = (self.sub >> i) & 1, (self.sub >> j) & 1
                A = self.sub[(bi == 1) & (bj == 0)]
                self._pidx.append((pos[A], pos[A - (1 << i) + (1 << j)]))
        else:
            self.Et32 = self.Et.astype(np.float32)

    # initial states
    def initial_state(self):
        if self.mixer == "x":
            N = 2 ** self.n
            return np.full(N, 1 / np.sqrt(N), dtype=self.dtype)
        return np.full(self.sub.size, 1 / np.sqrt(self.sub.size), dtype=self.dtype)

    def apply_cost(self, psi, gamma_t):
        e = self.Et32 if self.mixer == "x" else self.Et_sub
        ph = np.float32(-gamma_t) * e
        psi *= (np.cos(ph) + 1j * np.sin(ph)).astype(self.dtype)

    def apply_mixer(self, psi, beta):
        c, s = np.float32(np.cos(beta)), np.float32(np.sin(beta))
        if self.mixer == "x":
            # RX(2 beta) on every qubit, in place (fewer temporaries than the previous version; same maths)
            n = self.n
            cc, ms = np.complex64(c), np.complex64(-1j * s)
            for i in range(n):
                v = psi.reshape(2 ** (n - 1 - i), 2, 2 ** i)
                a, b = v[:, 0, :], v[:, 1, :]
                t0 = a * ms
                a *= cc
                a += ms * b
                b *= cc
                b += t0
        else:
            for A, B in self._pidx:
                a, b = psi[A], psi[B]
                psi[A], psi[B] = c * a - 1j * s * b, -1j * s * a + c * b

    def _evolve(self, gammas_t, betas):
        psi = self.initial_state()
        for g, b in zip(gammas_t, betas):
            self.apply_cost(psi, g)
            self.apply_mixer(psi, b)
        return psi

    def state(self, gammas_t, betas):
        """Full 2^n statevector (complex128)."""
        psi = self._evolve(gammas_t, betas)
        if self.mixer == "x":
            return psi.astype(complex)
        full = np.zeros(2 ** self.n, dtype=complex)
        full[self.sub] = psi
        return full

    def expectation(self, params):
        p = len(params) // 2
        psi = self._evolve(params[:p], params[p:])
        prob = (psi.real.astype(np.float64) ** 2 + psi.imag.astype(np.float64) ** 2)
        e = self.Et if self.mixer == "x" else self.Et_sub
        return float(prob @ e / prob.sum())

    def physical_gammas(self, gammas_t):
        return [g / self.scale for g in gammas_t]


def ring_pairs(n):
    """Even pairs then odd pairs of a ring (parity-ordered XY mixer)."""
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, (i + 1) % n) for i in range(1, n, 2)]
    return even + odd


# ----------------------------------------------------------------------------- circuit IR
def build_qaoa_circuit(c0, q, Qp, gammas, betas, mixer="x", decompose_rzz=False, measure=True,
                       symbolic=False):
    """Gate list (intermediate representation) built ONLY from the QUBO coefficients.

    gammas are PHYSICAL angles (gamma = gamma_tilde / s). Each op is a dict
    {gate, qubits, angle, label, layer, block}. With symbolic=True the angles are kept
    as coefficient multipliers so a parametrised circuit can be drawn/exported.
    """
    offset, h, J = to_ising(c0, q, Qp)
    n = q.size
    ops = []
    if mixer == "x":
        for i in range(n):
            ops.append({"gate": "h", "qubits": [i], "angle": None, "block": "init", "layer": 0})
    else:
        ops.append({"gate": "dicke_prep", "qubits": list(range(n)), "angle": None, "block": "init", "layer": 0})
    for layer, (g, b) in enumerate(zip(gammas, betas), start=1):
        for i in range(n):
            ops.append({"gate": "rz", "qubits": [i], "angle": 2 * g * h[i], "coef": h[i], "factor": 2,
                        "block": "cost", "layer": layer})
        for i in range(n):
            for j in range(i + 1, n):
                if J[i, j] == 0:
                    continue
                if decompose_rzz:
                    ops.append({"gate": "cx", "qubits": [i, j], "angle": None, "block": "cost", "layer": layer, "pair": (i, j)})
                    ops.append({"gate": "rz", "qubits": [j], "angle": 2 * g * J[i, j], "coef": J[i, j], "factor": 2,
                                "block": "cost", "layer": layer, "pair": (i, j)})
                    ops.append({"gate": "cx", "qubits": [i, j], "angle": None, "block": "cost", "layer": layer, "pair": (i, j)})
                else:
                    ops.append({"gate": "rzz", "qubits": [i, j], "angle": 2 * g * J[i, j], "coef": J[i, j], "factor": 2,
                                "block": "cost", "layer": layer})
        if mixer == "x":
            for i in range(n):
                ops.append({"gate": "rx", "qubits": [i], "angle": 2 * b, "block": "mixer", "layer": layer})
        else:
            for i, j in ring_pairs(n):
                ops.append({"gate": "xy", "qubits": [i, j], "angle": 2 * b, "block": "mixer", "layer": layer})
    if measure:
        for i in range(n):
            ops.append({"gate": "measure", "qubits": [i], "angle": None, "block": "measure", "layer": len(gammas) + 1})
    if symbolic:
        for o in ops:
            o["angle"] = None
    return ops


def simulate_circuit(ops, n, K=None):
    """Gate-by-gate statevector execution of the IR (generic, slower; used for verification)."""
    N = 2 ** n
    psi = np.zeros(N, dtype=complex)
    psi[0] = 1.0
    idx = np.arange(N, dtype=np.int64)
    for o in ops:
        g, qs, th = o["gate"], o["qubits"], o["angle"]
        if g == "h":
            i = qs[0]
            v = psi.reshape(2 ** (n - 1 - i), 2, 2 ** i)
            a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = (a + b) / np.sqrt(2)
            v[:, 1, :] = (a - b) / np.sqrt(2)
        elif g == "dicke_prep":
            w = np.array([bin(k).count("1") for k in range(N)])
            psi = np.where(w == K, 1.0 / np.sqrt(comb(n, K)), 0).astype(complex)
        elif g == "rz":
            z = 1 - 2 * ((idx >> qs[0]) & 1)
            psi *= np.exp(-1j * th / 2 * z)
        elif g == "rzz":
            z = (1 - 2 * ((idx >> qs[0]) & 1)) * (1 - 2 * ((idx >> qs[1]) & 1))
            psi *= np.exp(-1j * th / 2 * z)
        elif g == "cx":
            c, t = qs
            sel = ((idx >> c) & 1) == 1
            src = idx[sel] ^ (1 << t)
            new = psi.copy()
            new[idx[sel]] = psi[src]
            psi = new
        elif g == "rx":
            i = qs[0]
            c, s = np.cos(th / 2), np.sin(th / 2)
            v = psi.reshape(2 ** (n - 1 - i), 2, 2 ** i)
            a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = c * a - 1j * s * b
            v[:, 1, :] = -1j * s * a + c * b
        elif g == "xy":
            i, j = qs
            c, s = np.cos(th / 2), np.sin(th / 2)
            bi, bj = (idx >> i) & 1, (idx >> j) & 1
            A = idx[(bi == 1) & (bj == 0)]
            B = A - (1 << i) + (1 << j)
            a, b = psi[A].copy(), psi[B].copy()
            psi[A] = c * a - 1j * s * b
            psi[B] = -1j * s * a + c * b
        elif g == "measure":
            pass
        else:
            raise ValueError(g)
    return psi


def to_qasm2(ops, n):
    """OpenQASM 2.0 export (qelib1.inc gates). XY mixer / Dicke prep are written as
    comments + standard decompositions are not attempted (extension only)."""
    L = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", f"creg c[{n}];"]
    for o in ops:
        g, qs, th = o["gate"], o["qubits"], o["angle"]
        if g == "h":
            L.append(f"h q[{qs[0]}];")
        elif g == "rz":
            L.append(f"rz({float(th)!r}) q[{qs[0]}];")
        elif g == "rzz":
            L.append(f"rzz({float(th)!r}) q[{qs[0]}],q[{qs[1]}];")
        elif g == "cx":
            L.append(f"cx q[{qs[0]}],q[{qs[1]}];")
        elif g == "rx":
            L.append(f"rx({float(th)!r}) q[{qs[0]}];")
        elif g == "measure":
            L.append(f"measure q[{qs[0]}] -> c[{qs[0]}];")
        elif g == "xy":
            # exp(-i theta/4 (XX+YY)) == rxx(theta/2) ryy(theta/2) on (i,j)  (XX and YY commute)
            L.append(f"rxx({float(th) / 2!r}) q[{qs[0]}],q[{qs[1]}];")
            L.append(f"ryy({float(th) / 2!r}) q[{qs[0]}],q[{qs[1]}];")
        elif g == "dicke_prep":
            # FIX (audit P0): the previous version wrote only a comment here, so the file was not an executable
            # circuit. The legacy IR cannot express the Dicke preparation; use circuit_builders + qiskit.qasm3.
            raise NotImplementedError("dicke_prep is not a gate; export XY circuits with circuit_builders/qiskit.qasm3")
    return "\n".join(L) + "\n"


def parse_qasm2(text, n):
    """Minimal parser for the subset written by to_qasm2 (used in the round-trip test)."""
    import re
    ops = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"(h|rz|rzz|cx|rx|measure)(\(([^)]*)\))?\s+q\[(\d+)\](,q\[(\d+)\])?", line)
        if not m:
            continue
        g = m.group(1)
        th = float(m.group(3)) if m.group(3) else None
        qs = [int(m.group(4))] + ([int(m.group(6))] if m.group(6) else [])
        ops.append({"gate": g, "qubits": qs, "angle": th})
    return ops


# ----------------------------------------------------------------------------- gate-list executor
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])


def _one_qubit_matrix(name, prm):
    if name == "h":
        return np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
    if name == "x":
        return np.array([[0, 1], [1, 0]], complex)
    if name == "sx":
        return _SX
    t = prm[0] if prm else None
    if name == "rz":
        return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])
    if name == "rx":
        return np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])
    if name == "ry":
        return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], complex)
    raise ValueError(name)


def _apply_1q(psi, n, q, M, controls=()):
    """Apply 2x2 matrix M to qubit q (little-endian), optionally only where all control bits are 1."""
    v = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q)
    a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
    na, nb = M[0, 0] * a + M[0, 1] * b, M[1, 0] * a + M[1, 1] * b
    if controls:
        idx = np.arange(psi.size).reshape(v.shape[0], 2, v.shape[2])
        mask = np.ones(idx[:, 0, :].shape, bool)
        for c in controls:
            mask &= ((idx[:, 0, :] >> c) & 1) == 1
        na = np.where(mask, na, a)
        nb = np.where(mask, nb, b)
    v[:, 0, :] = na
    v[:, 1, :] = nb


def execute_gate_list(ops, n):
    """Independent NumPy statevector execution of a gate list exported by circuit_builders.gate_list
    (logical or transpiled circuits). Starts from |0...0>; measurements and barriers are ignored."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    idx = np.arange(2 ** n, dtype=np.int64)
    for o in ops:
        g, qs, prm = o["name"], o["qubits"], o["params"]
        if g in ("barrier", "measure"):
            continue
        if g in ("h", "x", "sx", "rz", "rx", "ry"):
            _apply_1q(psi, n, qs[0], _one_qubit_matrix(g, prm))
        elif g == "cx":
            _apply_1q(psi, n, qs[1], _one_qubit_matrix("x", []), controls=(qs[0],))
        elif g == "cry":
            _apply_1q(psi, n, qs[1], _one_qubit_matrix("ry", prm), controls=(qs[0],))
        elif g == "rzz":
            z = (1 - 2 * ((idx >> qs[0]) & 1)) * (1 - 2 * ((idx >> qs[1]) & 1))
            psi *= np.exp(-0.5j * prm[0] * z)
        elif g in ("rxx", "ryy"):
            i, j = qs
            t = prm[0]
            c, s = np.cos(t / 2), np.sin(t / 2)
            bi, bj = (idx >> i) & 1, (idx >> j) & 1
            # exp(-i t/2 P_i P_j) mixes |b_i b_j> with |~b_i ~b_j>; for YY the phase is -1 on equal bits
            A = idx[(bi == 0)]
            B = A ^ (1 << i) ^ (1 << j)
            sign = np.ones(A.size)
            if g == "ryy":
                sign = np.where(((A >> j) & 1) == 0, -1.0, 1.0)   # Y_i Y_j |00> = -|11>, Y_i Y_j |01> = +|10>
            a, b = psi[A].copy(), psi[B].copy()
            psi[A] = c * a - 1j * s * sign * b
            psi[B] = -1j * s * sign * a + c * b
        else:
            raise ValueError(f"gate {g} not supported by the NumPy executor")
    return psi
