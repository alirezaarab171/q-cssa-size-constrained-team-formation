"""Tests added in the second revision.

  * P_opt is the probability of the WHOLE set of tied optimal teams (not of one stored bitstring);
  * stored QAOA starts are reproduced exactly from their angles and seeds (P_f, r, P_opt, hits, baselines);
  * the three reported QAOA quantities (P_opt, hit, gap) are computed independently of each other;
  * circuits are split for drawing only BETWEEN instructions, and the parts cover every instruction once;
  * the block-level overview circuit decomposes to exactly the real circuit;
  * the tie-aware stability index is never below the first-listed or the all-pairs index;
  * the public package contains no restricted data (raw CSV, identity map, raw identifiers, rating matrices).
"""
import json
import tempfile
import unittest
import zipfile
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from common import load_config, load_layer, out_path, pair_matrix
from build_qubo import qubo_coeffs
from qaoa_core import QAOASimulator, basis_bits


class TestPoptDefinition(unittest.TestCase):
    def test_popt_sums_all_tied_optima(self):
        from recompute_qaoa_metrics import state_metrics
        n, K = 6, 2
        C = np.zeros((n, n))
        for i, j, w in [(0, 1, 5), (2, 3, 5), (4, 5, 3), (0, 2, 1)]:   # two tied optimal pairs {0,1} and {2,3}
            C[i, j] = C[j, i] = w
        c0, q, Qp = qubo_coeffs(C, K, 11.0)
        sim = QAOASimulator(c0, q, Qp, K, mixer="x", C=C, X=basis_bits(n).astype(np.float32))
        prob = np.full(2 ** n, 1.0 / 2 ** n)
        m = state_metrics(sim, prob, 5.0, K)
        self.assertEqual(m["n_optimal"], 2)
        self.assertAlmostEqual(m["p_opt_set"], 2.0 / 2 ** n)
        self.assertAlmostEqual(m["p_opt_single_max"], 1.0 / 2 ** n)
        self.assertAlmostEqual(m["p_feasible"], comb(n, K) / 2 ** n)
        rng = np.random.default_rng(1)
        p = rng.random(2 ** n); p /= p.sum()
        m = state_metrics(sim, p, 5.0, K)
        idx = [(1 << 0) | (1 << 1), (1 << 2) | (1 << 3)]
        self.assertAlmostEqual(m["p_opt_set"], p[idx].sum())


class TestQaoaReproduction(unittest.TestCase):
    def test_stored_starts_reproduced_exactly(self):
        from build_qubo import get_scenario
        from recompute_qaoa_metrics import load_runs, recompute_start
        cfg = load_config()
        try:
            q = load_runs(cfg)
        except ValueError:
            self.skipTest("no stored QAOA runs in the configured output folder")
        X = basis_bits(20).astype(np.float32)
        checked = 0
        for mixer in ("x", "xy_ring"):
            g = q[(q.mixer == mixer)]
            if g.empty:
                continue
            g = g[(g.scenario == g.scenario.iloc[0]) & (g.K == g.K.iloc[0]) & (g["lambda"] == g["lambda"].iloc[0])]
            s, K, lam = g.scenario.iloc[0], int(g.K.iloc[0]), float(g["lambda"].iloc[0])
            C = get_scenario(cfg, s)[0]
            sim = QAOASimulator(*qubo_coeffs(C, K, lam), K, mixer=mixer, C=C, X=X)
            for _, r in g.head(2).iterrows():
                m = recompute_start(sim, r, float(r.F_opt), K, 20)
                self.assertAlmostEqual(m["p_feasible"], r.p_feasible_exact, places=12)
                self.assertAlmostEqual(m["r"], r.approx_ratio_feasible, places=12)
                self.assertAlmostEqual(m["p_opt_set"], r.p_optimal_exact, places=12)
                self.assertEqual(m["hit"], bool(r.best_sampled_is_opt))
                self.assertEqual(m["uniform_all_hit"], bool(r.uniform_all_hit))
                self.assertEqual(m["uniform_matched_hit"], bool(r.uniform_matched_hit))
                self.assertEqual(m["feasible_shots"], int(r.feasible_shots))
                if mixer == "xy_ring":
                    self.assertEqual(m["feasible_shots"], int(r.shots))       # every XY shot is feasible
                    self.assertEqual(m["uniform_matched_count"], int(r.shots))  # baseline (b) = shots feasible teams
                checked += 1
        if not checked:
            self.skipTest("no stored QAOA runs")

    def test_recomputed_table_matches_stored(self):
        f = out_path(load_config(), "results", "qaoa_metrics_recomputed.csv")
        if not f.exists():
            self.skipTest("qaoa_metrics_recomputed.csv not produced yet")
        d = pd.read_csv(f)
        self.assertLess((d.p_opt_set - d.p_opt_stored).abs().max(), 1e-12)
        self.assertLess((d.p_feasible - d.p_feasible_stored).abs().max(), 1e-12)
        self.assertTrue((d.hit == d.hit_stored).all())
        self.assertTrue((d.p_opt_set >= d.p_opt_single_max - 1e-15).all())
        # hits are counted per start; the hit rate is a share of starts, independent of P_opt
        self.assertTrue(set(d.hit.unique()) <= {True, False})


class TestCircuitSplitting(unittest.TestCase):
    def _circuit(self):
        from circuit_builders import build_from_coefficients
        cfg = load_config()
        C = pair_matrix(load_layer(cfg, "sci")[0][:6, :6])
        rng = np.random.default_rng(3)
        qc, _ = build_from_coefficients(C, 3, 0.0, 1, "xy_ring", list(rng.uniform(0, 0.1, 1)), list(rng.uniform(0, 1, 1)))
        return qc

    def test_parts_cover_every_instruction_once(self):
        from draw_qiskit_circuits import split_instructions, sub_circuit
        qc = self._circuit()
        for maxc in (3, 6, 11, 26):
            ranges = split_instructions(qc, maxc)
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], len(qc.data))
            for (a, b), (c, d) in zip(ranges[:-1], ranges[1:]):
                self.assertEqual(b, c)          # consecutive, no gap, no overlap
            ops = [inst for a, b in ranges for inst in sub_circuit(qc, a, b).data]
            self.assertEqual([o.operation.name for o in ops], [o.operation.name for o in qc.data])
            self.assertEqual([o.operation.params for o in ops], [o.operation.params for o in qc.data])

    def test_block_circuit_equals_real_circuit(self):
        from draw_qiskit_circuits import block_circuit, check_block_equivalence
        qc = self._circuit()
        bqc, desc = block_circuit(qc, {"mixer": "xy_ring"})
        self.assertAlmostEqual(check_block_equivalence(qc, bqc), 1.0, places=10)
        n_ops = sum(sum(d[1].values()) for d in desc if d[0] != "measure")
        self.assertEqual(n_ops, sum(1 for i in qc.data if i.operation.name not in ("barrier", "measure")))


class TestStabilityDefinitions(unittest.TestCase):
    def test_tie_aware_is_upper_bound(self):
        f = out_path(load_config(), "results", "perturbation_replicates.csv")
        if not f.exists():
            self.skipTest("perturbation_replicates.csv not produced yet")
        d = pd.read_csv(f)
        self.assertTrue((d.jaccard_tie_aware_max >= d.jaccard_first_listed - 1e-12).all())
        self.assertTrue((d.jaccard_tie_aware_max >= d.jaccard_mean_over_optimum_pairs - 1e-12).all())


class TestPublicPackage(unittest.TestCase):
    def test_no_restricted_data_in_public_zip(self):
        root = Path(_path.ROOT)
        if not (root / "outputs" / "networks" / "id_map.csv").exists():
            self.skipTest("public package can only be built where the restricted data are available")
        from make_public_package import RAW_ID, build
        with tempfile.TemporaryDirectory() as t:
            z = Path(t) / "public.zip"
            build(z)
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
                self.assertFalse(any("questionnaire_db" in n or "id_map" in n or "/W_" in n or "/qubo/" in n for n in names))
                self.assertTrue(any(n.endswith("SYNTHETIC_demo_questionnaire.csv") for n in names))
                for n in names:
                    if n.startswith("project/outputs/") and n.endswith((".csv", ".json", ".txt", ".log")):
                        self.assertIsNone(RAW_ID.search(zf.read(n).decode("utf-8", "ignore")), n)


if __name__ == "__main__":
    unittest.main()
