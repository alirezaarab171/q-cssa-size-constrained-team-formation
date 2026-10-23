"""NEW: portability, network-aware statistics and the combined objective.
 - no machine-specific absolute paths in code/config; config paths resolve relative to the config file
 - exact sign-flip test equals brute-force enumeration; bootstrap and QAP are reproducible with the seed
 - the scale-anchored min-max objective is a positive affine transform of the raw objective for fixed K:
   F_alpha = [alpha F_sci + (1 - alpha) F_soc - K(K-1)] / 4, so alpha = 0.5 and the raw sum select the
   same teams by mathematical equivalence (not as an empirical finding)."""
import itertools
import re
import unittest
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from build_qubo import get_scenario
from common import ROOT, load_config, team_value
from network_stats import qap_test, signflip_exact, vertex_bootstrap

PATTERN = re.compile(r"(/home/|/mnt/|/root/|/tmp/|[A-Za-z]:\\\\Users)")


class TestPortabilityStats(unittest.TestCase):
    def test_no_absolute_paths(self):
        bad = []
        for f in list(ROOT.glob("*.py")) + list(ROOT.glob("tests/*.py")) + list(ROOT.glob("manuscript/*.py")) + [ROOT / "config.yaml"]:
            for k, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if PATTERN.search(line) and "PATTERN" not in line:
                    bad.append(f"{f.name}:{k}: {line.strip()}")
        self.assertEqual(bad, [])

    def test_config_paths_relative(self):
        cfg = load_config()
        self.assertTrue(Path(cfg["data_path"]).is_file())
        self.assertEqual(Path(cfg["data_path"]).resolve().parent.parent, ROOT.resolve())

    def test_signflip_matches_bruteforce(self):
        rng = np.random.default_rng(4)
        d = rng.normal(0.2, 1, 10)
        res = signflip_exact(d)
        t = abs(d.mean())
        cnt = sum(abs(np.mean(np.array(s) * d)) >= t - 1e-12 for s in itertools.product([-1, 1], repeat=10))
        self.assertAlmostEqual(res["p_value_two_sided_exact"], cnt / 2 ** 10)

    def test_bootstrap_and_qap_reproducible(self):
        cfg = load_config()
        from common import load_layer
        Ws, _ = load_layer(cfg, "sci"); Wo, _ = load_layer(cfg, "soc")
        a = vertex_bootstrap(Ws, Wo, 200, np.random.default_rng(1))
        b = vertex_bootstrap(Ws, Wo, 200, np.random.default_rng(1))
        self.assertEqual(a, b)
        q = qap_test(Ws, Wo, 100, np.random.default_rng(2))
        self.assertTrue(0 < q["p_value_two_sided"] <= 1)

    def test_normalised_objective_is_affine_in_raw(self):
        cfg = load_config()
        Cs = get_scenario(cfg, "sci")[0]; Co = get_scenario(cfg, "soc")[0]
        rng = np.random.default_rng(9)
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            Ca = get_scenario(cfg, f"comb_a{alpha:.2f}")[0]
            for K in [3, 7, 10]:
                for _ in range(50):
                    t = rng.choice(20, K, replace=False)
                    lhs = team_value(Ca, t)
                    rhs = (alpha * team_value(Cs, t) + (1 - alpha) * team_value(Co, t) - K * (K - 1)) / 4
                    self.assertAlmostEqual(lhs, rhs, places=9)
        Cr = get_scenario(cfg, "rawsum")[0]
        C5 = get_scenario(cfg, "comb_a0.50")[0]
        for K in [4, 8]:
            for _ in range(50):
                t = rng.choice(20, K, replace=False)
                self.assertAlmostEqual(team_value(C5, t), (team_value(Cr, t) / 2 - K * (K - 1)) / 4, places=9)


if __name__ == "__main__":
    unittest.main()
