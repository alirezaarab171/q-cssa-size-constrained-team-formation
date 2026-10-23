"""NEW: Dicke-state preparation and Hamming-weight conservation of the XY mixer.
 - |D^n_k> from real gates (X, CX, CRY): normalised, support only on weight-k strings, uniform amplitudes
   (all n <= 8 and every k exhaustively; n = 20, k = 5 on the full 2^20 statevector)
 - [H_XY, sum_i Z_i] = 0 for the ring XY Hamiltonian, and every RXX(b)RYY(b) pair gate commutes with sum Z
 - the XY mixer layer maps every computational basis state to states of the same Hamming weight (n = 5)
 - the real 20-qubit XY-QAOA circuit has zero probability outside |x| = K."""
import unittest
from math import comb

import numpy as np

import _path  # noqa: F401
from circuit_builders import build_from_coefficients, dicke_state_circuit, ring_pairs
from common import load_config, load_layer, pair_matrix
from test_qiskit_circuits import op


def weights(n):
    return np.array([bin(i).count("1") for i in range(2 ** n)])


class TestDickeXY(unittest.TestCase):
    def test_dicke_small_exhaustive(self):
        from qiskit.quantum_info import Statevector
        for n in range(2, 9):
            w = weights(n)
            for k in range(0, n + 1):
                sv = Statevector(dicke_state_circuit(n, k)).data
                self.assertAlmostEqual(float(np.sum(np.abs(sv) ** 2)), 1.0, places=12)
                self.assertLess(float(np.sum(np.abs(sv[w != k]) ** 2)), 1e-24)
                amp = sv[w == k]
                np.testing.assert_allclose(np.abs(amp), 1 / np.sqrt(comb(n, k)), atol=1e-12)
                ph = amp / amp[0]
                np.testing.assert_allclose(ph, 1.0, atol=1e-10)         # equal phases -> exactly |D^n_k>

    def test_dicke_20_5(self):
        from qiskit.quantum_info import Statevector
        qc = dicke_state_circuit(20, 5)
        self.assertEqual(set(qc.count_ops()) - {"x", "cx", "cry"}, set())    # only standard gates
        sv = Statevector(qc).data
        w = weights(20)
        self.assertLess(float(np.sum(np.abs(sv[w != 5]) ** 2)), 1e-20)
        np.testing.assert_allclose(np.abs(sv[w == 5]), 1 / np.sqrt(comb(20, 5)), atol=1e-10)

    def test_xy_hamiltonian_commutes_with_total_z(self):
        for n in range(3, 7):
            Hxy = sum(op(n, {i: "X", j: "X"}) + op(n, {i: "Y", j: "Y"}) for i, j in ring_pairs(n))
            Ztot = sum(op(n, {i: "Z"}) for i in range(n))
            self.assertTrue(np.allclose(Hxy @ Ztot - Ztot @ Hxy, 0))
            for i, j in ring_pairs(n):
                from scipy.linalg import expm
                U = expm(-0.5j * 0.77 * op(n, {i: "X", j: "X"})) @ expm(-0.5j * 0.77 * op(n, {i: "Y", j: "Y"}))
                self.assertTrue(np.allclose(U @ Ztot, Ztot @ U))

    def test_mixer_layer_preserves_weight_all_inputs(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        n = 5
        qc = QuantumCircuit(n)
        for i, j in ring_pairs(n):
            qc.rxx(0.91, i, j); qc.ryy(0.91, i, j)
        U = Operator(qc).data
        w = weights(n)
        for b in range(2 ** n):
            out = U[:, b]
            self.assertLess(float(np.sum(np.abs(out[w != w[b]]) ** 2)), 1e-24)

    def test_real_20_qubit_xy_circuit_stays_feasible(self):
        from qiskit.quantum_info import Statevector
        cfg = load_config()
        W, _ = load_layer(cfg, "sci")
        C = pair_matrix(W)
        K = 5
        qc, _ = build_from_coefficients(C, K, 200.0, 1, "xy_ring", [0.031], [0.42], measure=False)
        sv = Statevector(qc).data
        self.assertLess(float(np.sum(np.abs(sv[weights(20) != K]) ** 2)), 1e-20)


if __name__ == "__main__":
    unittest.main()
