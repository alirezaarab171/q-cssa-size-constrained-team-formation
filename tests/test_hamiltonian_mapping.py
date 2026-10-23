"""(c) QUBO energy == eigenvalue of H_C after x_i -> (I - Z_i)/2 (3- and 4-variable cases, real data);
(d) RZ/RZZ/RX sign and angle conventions match the Qiskit definitions; cost layer == exp(-i gamma H_C);
(f) the real circuit is built from the coefficients read from the QUBO file; QASM round trip;
the fast simulator equals gate-by-gate execution of the drawn circuit."""
import itertools
import unittest

import numpy as np

import _path  # noqa: F401
from build_qubo import energy_poly, qubo_coeffs, read_qubo_file, to_ising, write_qubo_files
from common import load_config, load_layer, out_path, pair_matrix
from qaoa_core import (QAOASimulator, build_qaoa_circuit, ising_diag, parse_qasm2, simulate_circuit,
                       to_qasm2)

I2 = np.eye(2)
Z = np.diag([1.0, -1.0])
X = np.array([[0, 1], [1, 0]], dtype=complex)


def kron_all(mats):
    out = np.array([[1.0]])
    for m in mats:
        out = np.kron(out, m)
    return out


def op_on(n, i, m):
    """Operator m on qubit i, little-endian (qubit 0 = least significant bit = rightmost factor)."""
    mats = [I2] * n
    mats[n - 1 - i] = m
    return kron_all(mats)


def expm_herm(H, t):
    w, V = np.linalg.eigh(H)
    return V @ np.diag(np.exp(-1j * t * w)) @ V.conj().T


class TestHamiltonian(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        W, _ = load_layer(cfg, "sci")
        self.cfg = cfg
        self.Wfull = W

    def _check(self, n, K, lam):
        C = pair_matrix(self.Wfull[:n, :n])
        c0, q, Qp = qubo_coeffs(C, K, lam)
        offset, h, J = to_ising(c0, q, Qp)
        # explicit matrix H_C built from Pauli Z operators
        H = offset * np.eye(2 ** n)
        for i in range(n):
            H += h[i] * op_on(n, i, Z)
            for j in range(i + 1, n):
                H += J[i, j] * op_on(n, i, Z) @ op_on(n, j, Z)
        self.assertTrue(np.allclose(H, np.diag(np.diag(H))))
        d = ising_diag(offset, h, J)
        for b in range(2 ** n):
            x = np.array([(b >> i) & 1 for i in range(n)], float)
            e = energy_poly(x, c0, q, Qp)
            self.assertAlmostEqual(H[b, b], e, places=9)
            self.assertAlmostEqual(d[b], e, places=9)
            # projector form: x_i -> (I - Z_i)/2
        return C, c0, q, Qp, H

    def test_three_and_four_variables(self):
        self._check(3, 1, 11.0)
        self._check(4, 2, 21.0)

    def test_gate_conventions_qiskit(self):
        th = 0.731
        RZ = np.diag([np.exp(-1j * th / 2), np.exp(1j * th / 2)])            # qiskit RZGate
        RX = np.array([[np.cos(th / 2), -1j * np.sin(th / 2)], [-1j * np.sin(th / 2), np.cos(th / 2)]])
        RZZ = np.diag(np.exp(-1j * th / 2 * np.array([1, -1, -1, 1])))       # qiskit RZZGate
        self.assertTrue(np.allclose(RZ, expm_herm(Z, th / 2)))
        self.assertTrue(np.allclose(RX, expm_herm(X, th / 2)))
        self.assertTrue(np.allclose(RZZ, expm_herm(np.kron(Z, Z), th / 2)))
        # the IR simulator applies exactly these matrices
        for g, M, nq in [("rz", RZ, 1), ("rx", RX, 1), ("rzz", RZZ, 2)]:
            U = np.zeros((2 ** nq, 2 ** nq), complex)
            for b in range(2 ** nq):
                psi0 = np.zeros(2 ** nq, complex)
                psi0[b] = 1
                psi = _apply_single(g, th, nq, psi0)
                U[:, b] = psi
            self.assertTrue(np.allclose(U, M), g)
        # CNOT-RZ-CNOT == RZZ (decomposition used in the drawings)
        ops_a = [{"gate": "cx", "qubits": [0, 1], "angle": None}, {"gate": "rz", "qubits": [1], "angle": th},
                 {"gate": "cx", "qubits": [0, 1], "angle": None}]
        ops_b = [{"gate": "rzz", "qubits": [0, 1], "angle": th}]
        for b in range(4):
            pa = _run_from_basis(ops_a, 2, b)
            pb = _run_from_basis(ops_b, 2, b)
            self.assertTrue(np.allclose(pa, pb))

    def test_cost_layer_equals_exp(self):
        C, c0, q, Qp, H = self._check(4, 2, 21.0)
        offset, h, J = to_ising(c0, q, Qp)
        gamma = 0.0123
        ops = build_qaoa_circuit(c0, q, Qp, [gamma], [0.0], mixer="x", measure=False)
        cost_ops = [o for o in ops if o["block"] == "cost"]
        U = np.zeros((16, 16), complex)
        for b in range(16):
            U[:, b] = _run_from_basis(cost_ops, 4, b)
        target = expm_herm(H, gamma) * np.exp(1j * gamma * offset)   # global phase removed
        self.assertTrue(np.allclose(U, target, atol=1e-10))
        # decomposed version too
        ops_d = build_qaoa_circuit(c0, q, Qp, [gamma], [0.0], mixer="x", decompose_rzz=True, measure=False)
        Ud = np.zeros((16, 16), complex)
        for b in range(16):
            Ud[:, b] = _run_from_basis([o for o in ops_d if o["block"] == "cost"], 4, b)
        self.assertTrue(np.allclose(Ud, target, atol=1e-10))

    def test_circuit_built_from_qubo_file(self):
        cfg = self.cfg
        for layer in ["sci", "soc"]:
            W, ids = load_layer(cfg, layer)
            C = pair_matrix(W)
            f = write_qubo_files(cfg, layer, 5, 200.0, C, ids)
            c0, q, Qp, meta = read_qubo_file(f)
            offset, h, J = to_ising(c0, q, Qp)
            g, b = 0.0021, 0.37
            ops = build_qaoa_circuit(c0, q, Qp, [g], [b])
            rz = [o for o in ops if o["gate"] == "rz"]
            rzz = [o for o in ops if o["gate"] == "rzz"]
            self.assertEqual(len(rz), 20)
            self.assertEqual(len(rzz), 190)
            for o in rz:
                self.assertAlmostEqual(o["angle"], 2 * g * h[o["qubits"][0]])
            for o in rzz:
                i, j = o["qubits"]
                self.assertAlmostEqual(o["angle"], 2 * g * (2 * 200.0 - C[i, j]) / 4.0)
            # layer- and K-dependence: different layer or K -> different angles
            c0b, qb, Qpb = qubo_coeffs(C, 6, 200.0)
            ops6 = build_qaoa_circuit(c0b, qb, Qpb, [g], [b])
            self.assertFalse(np.allclose([o["angle"] for o in ops if o["gate"] == "rz"],
                                         [o["angle"] for o in ops6 if o["gate"] == "rz"]))

    def test_simulator_equals_circuit_and_qasm_roundtrip(self):
        C = pair_matrix(self.Wfull[:6, :6])
        c0, q, Qp = qubo_coeffs(C, 3, 31.0)
        for mixer in ["x", "xy_ring"]:
            sim = QAOASimulator(c0, q, Qp, 3, mixer=mixer, C=C)
            gt, bt = [0.8, 0.35], [0.5, 1.1]
            psi = sim.state(gt, bt)
            ops = build_qaoa_circuit(c0, q, Qp, sim.physical_gammas(gt), bt, mixer=mixer)
            phi = simulate_circuit(ops, 6, K=3)
            self.assertGreater(abs(np.vdot(psi, phi)) ** 2, 1 - 1e-5)
        ops = build_qaoa_circuit(c0, q, Qp, [0.01], [0.4], mixer="x")
        back = parse_qasm2(to_qasm2(ops, 6), 6)
        self.assertEqual(len(back), len(ops))
        for a, b in zip(ops, back):
            self.assertEqual(a["gate"], b["gate"])
            self.assertEqual(list(a["qubits"]), b["qubits"])
            if a["angle"] is not None:
                self.assertAlmostEqual(a["angle"], b["angle"], places=12)


def _run_from_basis(ops, n, b):
    psi = np.zeros(2 ** n, complex)
    psi[b] = 1
    return _simulate_from(ops, n, psi)


def _simulate_from(ops, n, psi):
    # direct evolution
    N = 2 ** n
    idx = np.arange(N)
    for o in ops:
        g, qs, th = o["gate"], o["qubits"], o["angle"]
        if g == "rz":
            z = 1 - 2 * ((idx >> qs[0]) & 1)
            psi = psi * np.exp(-1j * th / 2 * z)
        elif g == "rzz":
            z = (1 - 2 * ((idx >> qs[0]) & 1)) * (1 - 2 * ((idx >> qs[1]) & 1))
            psi = psi * np.exp(-1j * th / 2 * z)
        elif g == "cx":
            c, t = qs
            new = psi.copy()
            sel = ((idx >> c) & 1) == 1
            new[idx[sel]] = psi[idx[sel] ^ (1 << t)]
            psi = new
        elif g == "rx":
            i = qs[0]
            new = psi.copy()
            for k in range(N):
                if not (k >> i) & 1:
                    a, bb = psi[k], psi[k | (1 << i)]
                    new[k] = np.cos(th / 2) * a - 1j * np.sin(th / 2) * bb
                    new[k | (1 << i)] = -1j * np.sin(th / 2) * a + np.cos(th / 2) * bb
            psi = new
    return psi


def _apply_single(g, th, nq, psi0):
    ops = [{"gate": g, "qubits": list(range(nq)), "angle": th}]
    return _simulate_from(ops, nq, psi0)


if __name__ == "__main__":
    unittest.main()
