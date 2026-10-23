"""(a) Original objective/penalty, polynomial QUBO and x^T Q x + c0 agree for many bitstrings (incl. constant)."""
import itertools
import unittest

import numpy as np

import _path  # noqa: F401
from build_qubo import energy_direct, energy_poly, qubo_coeffs, qubo_matrix, read_qubo_file, write_qubo_files
from common import load_config, load_layer, pair_matrix


class TestQuboEnergy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        W = rng.integers(1, 6, (7, 7)).astype(float)
        np.fill_diagonal(W, 0)
        self.C = pair_matrix(W)

    def test_all_bitstrings_small(self):
        for K, lam in [(2, 21.0), (3, 200.0), (4, 41.0)]:
            c0, q, Qp = qubo_coeffs(self.C, K, lam)
            Q = qubo_matrix(q, Qp)
            for bits in itertools.product([0, 1], repeat=7):
                x = np.array(bits, float)
                e1 = energy_direct(x, self.C, K, lam)
                e2 = energy_poly(x, c0, q, Qp)
                e3 = float(x @ Q @ x + c0)
                self.assertAlmostEqual(e1, e2, places=9)
                self.assertAlmostEqual(e1, e3, places=9)

    def test_feasible_energy_equals_minus_F(self):
        c0, q, Qp = qubo_coeffs(self.C, 3, 200.0)
        for team in itertools.combinations(range(7), 3):
            x = np.zeros(7); x[list(team)] = 1
            F = sum(self.C[i, j] for i, j in itertools.combinations(team, 2))
            self.assertAlmostEqual(energy_poly(x, c0, q, Qp), -F, places=9)

    def test_real_data_random_bitstrings(self):
        cfg = load_config()
        for layer in ["sci", "soc"]:
            W, _ = load_layer(cfg, layer)
            C = pair_matrix(W)
            c0, q, Qp = qubo_coeffs(C, 5, 200.0)
            rng = np.random.default_rng(1)
            for _ in range(500):
                x = rng.integers(0, 2, 20).astype(float)
                self.assertAlmostEqual(energy_direct(x, C, 5, 200.0), energy_poly(x, c0, q, Qp), places=6)

    def test_csv_roundtrip(self):
        cfg = load_config()
        W, ids = load_layer(cfg, "sci")
        C = pair_matrix(W)
        f = write_qubo_files(cfg, "sci", 5, 200.0, C, ids)
        c0, q, Qp, meta = read_qubo_file(f)
        c0b, qb, Qpb = qubo_coeffs(C, 5, 200.0)
        self.assertEqual(meta["K"], 5)
        self.assertAlmostEqual(c0, c0b)
        np.testing.assert_allclose(q, qb)
        np.testing.assert_allclose(Qp, Qpb)


if __name__ == "__main__":
    unittest.main()
