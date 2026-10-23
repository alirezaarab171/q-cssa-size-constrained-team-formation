"""NEW: Qiskit circuits built by circuit_builders (the single circuit source) are correct.
 - gate conventions RZ/RZZ/RX/RXX/RYY = exp(-i t P/2) (Qiskit library, little-endian)
 - CNOT-RZ-CNOT == RZZ
 - cost layer == exp(-i gamma H_C) up to the documented global phase exp(-i gamma theta0), n = 4..6
 - Qiskit statevector == fast simulator == legacy IR executor == NumPy gate-list executor (X and XY)
 - transpiled circuit == logical circuit; probabilities sum to 1."""
import unittest

import numpy as np
from scipy.linalg import expm

import _path  # noqa: F401
from build_qubo import qubo_coeffs, to_ising
from circuit_builders import (_cost_layer, build_from_coefficients, gate_list, ising_terms, zz_pair_order)
from common import load_config, load_layer, pair_matrix, state_fidelity
from qaoa_core import QAOASimulator, build_qaoa_circuit, execute_gate_list, simulate_circuit

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1.0, -1.0])}


def op(n, ops):
    """Tensor product with qubit 0 as the rightmost (least significant) factor."""
    M = np.array([[1.0 + 0j]])
    for q in reversed(range(n)):
        M = np.kron(M, PAULI[ops.get(q, "I")])
    return M


def H_matrix(offset, h, J):
    n = len(h)
    H = offset * np.eye(2 ** n, dtype=complex)
    for i in range(n):
        H += h[i] * op(n, {i: "Z"})
        for j in range(i + 1, n):
            H += J[i, j] * op(n, {i: "Z", j: "Z"})
    return H


class TestQiskitCircuits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        cls.W, _ = load_layer(cfg, "sci")

    def test_gate_conventions(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        t = 0.6173
        for name, P, nq in [("rz", {0: "Z"}, 1), ("rx", {0: "X"}, 1), ("rzz", {0: "Z", 1: "Z"}, 2),
                            ("rxx", {0: "X", 1: "X"}, 2), ("ryy", {0: "Y", 1: "Y"}, 2)]:
            qc = QuantumCircuit(nq)
            getattr(qc, name)(t, *range(nq))
            target = expm(-1j * t / 2 * op(nq, P))
            self.assertTrue(np.allclose(Operator(qc).data, target), name)

    def test_cnot_rz_cnot_equals_rzz(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        for t in [0.3, -1.7, 2.9]:
            a = QuantumCircuit(2); a.cx(0, 1); a.rz(t, 1); a.cx(0, 1)
            b = QuantumCircuit(2); b.rzz(t, 0, 1)
            self.assertTrue(np.allclose(Operator(a).data, Operator(b).data))

    def test_cost_layer_equals_exp(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        for n, K, lam in [(4, 2, 21.0), (5, 2, 21.0), (6, 3, 31.0)]:
            C = pair_matrix(self.W[:n, :n])
            for mixer in ["x", "xy_ring"]:
                offset, h, J = ising_terms(C, K, lam, mixer)
                g = 0.0137
                qc = QuantumCircuit(n)
                _cost_layer(qc, h, J, g, 1, zz_pair_order(n))
                U = Operator(qc.remove_final_measurements(inplace=False)).data
                target = expm(-1j * g * H_matrix(offset, h, J)) * np.exp(1j * g * offset)
                self.assertTrue(np.allclose(U, target, atol=1e-10), (n, mixer))

    def test_statevectors_agree_x_and_xy(self):
        from qiskit import transpile
        from qiskit.quantum_info import Statevector
        n, K, lam = 6, 3, 31.0
        C = pair_matrix(self.W[:n, :n])
        c0, q, Qp = qubo_coeffs(C, K, lam)
        for mixer in ["x", "xy_ring"]:
            sim = QAOASimulator(c0, q, Qp, K, mixer=mixer, C=C)
            gt, bt = [0.8, 0.35], [0.5, 1.1]
            psi_fast = sim.state(gt, bt)
            gph = sim.physical_gammas(gt)
            qc, _ = build_from_coefficients(C, K, lam, 2, mixer, gph, bt, measure=False)
            sv = Statevector(qc).data
            self.assertGreater(state_fidelity(sv, psi_fast), 1 - 1e-6, mixer)
            self.assertGreater(state_fidelity(execute_gate_list(gate_list(qc), n), sv), 1 - 1e-12, mixer)
            if mixer == "x":   # legacy intermediate representation (independent implementation)
                legacy = simulate_circuit(build_qaoa_circuit(c0, q, Qp, gph, bt, mixer="x"), n)
                self.assertGreater(state_fidelity(legacy, sv), 1 - 1e-12)
            tqc = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=1)
            svt = Statevector(tqc).data
            self.assertGreater(state_fidelity(svt, sv), 1 - 1e-10, mixer)
            self.assertAlmostEqual(float(np.sum(np.abs(sv) ** 2)), 1.0, places=12)
            np.testing.assert_allclose(np.sum(np.abs(psi_fast) ** 2), 1.0, atol=1e-5)
            if mixer == "x":
                ops_ = execute_gate_list(gate_list(tqc), n)
                self.assertGreater(state_fidelity(ops_, sv), 1 - 1e-10)

    def test_circuit_angles_come_from_hamiltonian(self):
        cfg = load_config()
        W, _ = load_layer(cfg, "soc")
        C = pair_matrix(W)
        offset, h, J = to_ising(*qubo_coeffs(C, 5, 200.0))
        g, b = 0.0021, 0.37
        qc, meta = build_from_coefficients(C, 5, 200.0, 1, "x", [g], [b])
        ops = gate_list(qc)
        rz = [o for o in ops if o["name"] == "rz"]
        rzz = [o for o in ops if o["name"] == "rzz"]
        rx = [o for o in ops if o["name"] == "rx"]
        self.assertEqual((len(rz), len(rzz), len(rx)), (20, 190, 20))
        for o in rz:
            self.assertAlmostEqual(o["params"][0], 2 * g * h[o["qubits"][0]])
        for o in rzz:
            i, j = o["qubits"]
            self.assertAlmostEqual(o["params"][0], 2 * g * J[min(i, j), max(i, j)])
        for o in rx:
            self.assertAlmostEqual(o["params"][0], 2 * b)
        # ratings enter BOTH angle families: RZ through the node strength s_i, RZZ through c_ij
        s = C.sum(1)
        np.testing.assert_allclose([o["params"][0] for o in rz], 2 * g * (200.0 * (2 * 5 - 20) / 2 + s / 4))


if __name__ == "__main__":
    unittest.main()
