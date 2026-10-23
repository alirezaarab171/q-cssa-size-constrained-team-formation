"""NEW (audit section 3): the QUBO energy computed along four independent paths must agree
   (1) definition  E = -F(x) + lambda (sum x - K)^2
   (2) polynomial  E = c0 + sum q_i x_i + sum_{i<j} q_ij x_i x_j
   (3) matrix      E = x^T Q x + c0
   (4) Hamiltonian eigenvalue after x_i -> (I - Z_i)/2 (explicit Pauli matrices for small n; Qiskit
       SparsePauliOp expectation in the computational basis state for n = 20)
for all bitstrings of small instances and for random 20-bit strings of the real data."""
import itertools
import unittest

import numpy as np

import _path  # noqa: F401
from build_qubo import energy_direct, energy_poly, ising_energy_z, qubo_coeffs, qubo_matrix, to_ising
from common import load_config, load_layer, pair_matrix


def pauli_hamiltonian(offset, h, J):
    from qiskit.quantum_info import SparsePauliOp
    n = len(h)
    terms = [("I" * n, offset)]
    for i in range(n):
        lab = ["I"] * n
        lab[n - 1 - i] = "Z"
        terms.append(("".join(lab), h[i]))
        for j in range(i + 1, n):
            if J[i, j] != 0:
                lab = ["I"] * n
                lab[n - 1 - i] = "Z"
                lab[n - 1 - j] = "Z"
                terms.append(("".join(lab), J[i, j]))
    return SparsePauliOp.from_list(terms)


class TestFourPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.Ws, _ = load_layer(cls.cfg, "sci")
        cls.Wo, _ = load_layer(cls.cfg, "soc")

    def test_coefficient_identities(self):
        C = pair_matrix(self.Ws)
        n = C.shape[0]
        for K, lam in [(3, 31.0), (5, 200.0), (10, 101.0)]:
            c0, q, Qp = qubo_coeffs(C, K, lam)
            self.assertAlmostEqual(c0, lam * K * K)
            np.testing.assert_allclose(q, lam * (1 - 2 * K))
            iu = np.triu_indices(n, 1)
            np.testing.assert_allclose(Qp[iu], 2 * lam - C[iu])
            Q = qubo_matrix(q, Qp)
            np.testing.assert_allclose(np.diag(Q), q)
            np.testing.assert_allclose(Q[iu], Qp[iu] / 2)
            np.testing.assert_allclose(Q, Q.T)
            # Ising coefficients in closed form: J_ij = (2 lam - c_ij)/4, h_i = lam (2K - N)/2 + s_i/4
            offset, h, J = to_ising(c0, q, Qp)
            np.testing.assert_allclose(J[iu], (2 * lam - C[iu]) / 4)
            np.testing.assert_allclose(h, lam * (2 * K - n) / 2 + C.sum(1) / 4)

    def test_all_bitstrings_small_with_pauli_matrices(self):
        from qiskit.quantum_info import Operator
        for layer_W in (self.Ws, self.Wo):
            C = pair_matrix(layer_W[:6, :6])
            for K, lam in [(2, 21.0), (3, 31.0), (3, 200.0)]:
                c0, q, Qp = qubo_coeffs(C, K, lam)
                Q = qubo_matrix(q, Qp)
                offset, h, J = to_ising(c0, q, Qp)
                H = Operator(pauli_hamiltonian(offset, h, J)).data
                self.assertTrue(np.allclose(H, np.diag(np.diag(H))))      # diagonal
                for bits in itertools.product([0, 1], repeat=6):
                    x = np.array(bits[::-1], float)                         # x_0 = least significant bit
                    idx = int("".join(map(str, bits)), 2)
                    e1 = energy_direct(x, C, K, lam)
                    e2 = energy_poly(x, c0, q, Qp)
                    e3 = float(x @ Q @ x + c0)
                    e4 = float(H[idx, idx].real)
                    e5 = ising_energy_z(1 - 2 * x, offset, h, J)
                    for e in (e2, e3, e4, e5):
                        self.assertAlmostEqual(e1, e, places=8)

    def test_random_20bit_strings_real_data(self):
        from qiskit.quantum_info import Statevector
        rng = np.random.default_rng(2026)
        for layer_W in (self.Ws, self.Wo):
            C = pair_matrix(layer_W)
            for K, lam in [(5, 200.0), (8, 81.0)]:
                c0, q, Qp = qubo_coeffs(C, K, lam)
                Q = qubo_matrix(q, Qp)
                offset, h, J = to_ising(c0, q, Qp)
                Hop = pauli_hamiltonian(offset, h, J)
                for k in range(60):
                    x = rng.integers(0, 2, 20).astype(float)
                    if k < 10:                                              # include feasible strings
                        x = np.zeros(20); x[rng.choice(20, K, replace=False)] = 1
                    label = "".join(str(int(v)) for v in x[::-1])          # Qiskit label: qubit 0 rightmost
                    e1 = energy_direct(x, C, K, lam)
                    e2 = energy_poly(x, c0, q, Qp)
                    e3 = float(x @ Q @ x + c0)
                    e4 = float(Statevector.from_label(label).expectation_value(Hop).real)
                    for e in (e2, e3, e4):
                        self.assertAlmostEqual(e1, e, places=6)


if __name__ == "__main__":
    unittest.main()
