"""(b) size penalty is zero for |x|=K and positive otherwise; (e) every method is scored with the
shared objective and only feasible teams are reported; lambda bound check over ALL 2^N states."""
import itertools
import unittest

import numpy as np
import pandas as pd

import _path  # noqa: F401
from build_qubo import energy_direct, lambda_lower_bound
from classical_baselines import METHODS, Counter
from common import load_config, load_layer, out_path, pair_matrix, team_value, team_value_directed
from solve_exact import exact_solve, full_energy_vector


class TestConstraints(unittest.TestCase):
    def test_penalty_zero_iff_feasible(self):
        C = np.zeros((6, 6))
        for K in range(1, 6):
            for bits in itertools.product([0, 1], repeat=6):
                x = np.array(bits, float)
                pen = energy_direct(x, C, K, 7.0)
                if x.sum() == K:
                    self.assertEqual(pen, 0.0)
                else:
                    self.assertGreater(pen, 0.0)

    def test_pair_and_directed_objective_agree(self):
        cfg = load_config()
        W, _ = load_layer(cfg, "soc")
        C = pair_matrix(W)
        rng = np.random.default_rng(3)
        for _ in range(200):
            t = rng.choice(20, 6, replace=False)
            self.assertAlmostEqual(team_value(C, t), team_value_directed(W, t))

    def test_lambda_bound_on_all_bitstrings(self):
        cfg = load_config()
        W, _ = load_layer(cfg, "sci")
        C = pair_matrix(W)
        for K in [3, 6, 10]:
            F = exact_solve(C, K)["F_opt"]
            for lam in [lambda_lower_bound(10.0, K) + 1, 200.0]:
                E, m = full_energy_vector(C, K, lam)
                self.assertEqual(int(m[E.argmin()]), K)
                self.assertAlmostEqual(float(E.min()), -F, places=6)

    def test_heuristics_feasible_and_rescored(self):
        cfg = load_config()
        W, _ = load_layer(cfg, "sci")
        C = pair_matrix(W)
        F = exact_solve(C, 5)["F_opt"]
        for name, fn in METHODS.items():
            team = fn(C, 5, np.random.default_rng(0), cfg, Counter())
            self.assertEqual(len(set(team)), 5, name)
            self.assertLessEqual(team_value(C, team), F + 1e-9, name)

    def test_saved_results_use_shared_objective(self):
        cfg = load_config()
        p = out_path(cfg, "results", "classical_runs.csv")
        if not p.exists():
            self.skipTest("classical_runs.csv not produced yet")
        df = pd.read_csv(p)
        from build_qubo import get_scenario
        cache = {}
        for _, r in df.sample(300, random_state=0).iterrows():
            if r.scenario not in cache:
                cache[r.scenario] = get_scenario(cfg, r.scenario)[0]
            t = list(map(int, str(r.team_idx).split()))
            self.assertEqual(len(t), r.K)
            self.assertAlmostEqual(team_value(cache[r.scenario], t), r.F, places=6)
            self.assertLessEqual(r.F, r.F_opt + 1e-9)


if __name__ == "__main__":
    unittest.main()
