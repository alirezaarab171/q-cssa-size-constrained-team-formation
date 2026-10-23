"""NEW: exported OpenQASM is executable, fidelities are proper, bit order is correct.
 - OpenQASM 3 (logical and transpiled) and OpenQASM 2 (transpiled) round trips reproduce the statevector;
   every instruction is a standard gate or defined in the file; no 'dicke_prep' macro (X and XY circuits)
 - the legacy exporter refuses to write a pseudo-gate instead of a circuit
 - state_fidelity is normalised, lies in [0, 1] and rejects values outside the tolerance
 - little-endian bit order: a team prepared with X gates and measured with Aer is decoded to the same
   variables x_i; basis-state indices decode identically."""
import unittest

import numpy as np

import _path  # noqa: F401
from build_qubo import qubo_coeffs
from circuit_builders import build_from_coefficients
from common import (load_config, load_layer, pair_matrix, state_fidelity, team_from_bitstring, team_from_index)
from qaoa_core import QAOASimulator, build_qaoa_circuit, to_qasm2
from validate_circuits import qasm_instruction_scan


class TestQasmFidelityBits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        W, _ = load_layer(cfg, "sci")
        cls.C = pair_matrix(W[:6, :6])

    def test_qasm_roundtrips(self):
        from qiskit import qasm2, qasm3, transpile
        from qiskit.quantum_info import Statevector
        for mixer in ["x", "xy_ring"]:
            qc, _ = build_from_coefficients(self.C, 3, 31.0, 2, mixer, [0.011, 0.02], [0.4, 0.9])
            ref = Statevector(qc.remove_final_measurements(inplace=False)).data
            t3 = qasm3.dumps(qc)
            scan = qasm_instruction_scan(t3)
            self.assertEqual(scan["undefined"], [], mixer)
            self.assertFalse(scan["contains_dicke_macro"])
            back = qasm3.loads(t3)
            self.assertGreater(state_fidelity(Statevector(back.remove_final_measurements(inplace=False)).data, ref), 1 - 1e-12)
            tqc = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=3)
            q2load = lambda t: qasm2.loads(t, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)   # Qiskit qelib1 incl. sx
            for txt, loader in [(qasm3.dumps(tqc), qasm3.loads), (qasm2.dumps(tqc), q2load)]:
                b2 = loader(txt)
                self.assertGreater(state_fidelity(Statevector(b2.remove_final_measurements(inplace=False)).data, ref),
                                   1 - 1e-10)
            self.assertEqual(qasm_instruction_scan(qasm3.dumps(tqc))["undefined"], [])
            if mixer == "xy_ring":
                self.assertIn("cry", t3)                                     # real Dicke-state gates are present

    def test_legacy_exporter_refuses_pseudo_gate(self):
        c0, q, Qp = qubo_coeffs(self.C, 3, 31.0)
        ops = build_qaoa_circuit(c0, q, Qp, [0.1], [0.2], mixer="xy_ring")
        with self.assertRaises(NotImplementedError):
            to_qasm2(ops, 6)

    def test_fidelity_properties(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=64) + 1j * rng.normal(size=64)
        b = rng.normal(size=64) + 1j * rng.normal(size=64)
        f = state_fidelity(a, b)
        self.assertTrue(0.0 <= f <= 1.0)
        self.assertAlmostEqual(state_fidelity(a, 3.7 * np.exp(0.4j) * a), 1.0, places=12)   # scale/phase invariant
        # complex64 rounding (the cause of the previous values slightly above 1) is absorbed by normalisation
        c0, q, Qp = qubo_coeffs(pair_matrix(load_layer(load_config(), "sci")[0][:8, :8]), 3, 31.0)
        sim = QAOASimulator(c0, q, Qp, 3, mixer="x")
        psi = sim.state([0.7], [0.3])
        self.assertLessEqual(state_fidelity(psi, psi.astype(np.complex64).astype(complex)), 1.0)
        with self.assertRaises(ValueError):
            state_fidelity(np.zeros(4), a[:4])

    def test_probabilities_sum_to_one(self):
        c0, q, Qp = qubo_coeffs(self.C, 3, 31.0)
        for mixer in ["x", "xy_ring"]:
            sim = QAOASimulator(c0, q, Qp, 3, mixer=mixer, C=self.C)
            p = np.abs(sim.state([0.5, 0.2], [0.3, 0.9])) ** 2
            self.assertAlmostEqual(float(p.sum()), 1.0, places=5)

    def test_little_endian_team_decoding(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator
        n = 20
        for team in [[0], [19], [1, 4, 7, 12, 18], [0, 2, 3, 5, 8, 13, 19]]:
            qc = QuantumCircuit(n, n)
            for i in team:
                qc.x(i)
            qc.measure(range(n), range(n))
            sim = AerSimulator(seed_simulator=5)
            counts = sim.run(transpile(qc, sim), shots=16).result().get_counts()
            self.assertEqual(len(counts), 1)
            bitstring = next(iter(counts))
            self.assertEqual(team_from_bitstring(bitstring), sorted(team))
            index = int(bitstring, 2)
            self.assertEqual(team_from_index(index, n), sorted(team))


if __name__ == "__main__":
    unittest.main()
