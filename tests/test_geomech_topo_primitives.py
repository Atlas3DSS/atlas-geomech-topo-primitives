"""Unit tests for the PVFT-GEOMECH-TOPO-PRIMITIVES-01 falsification suite."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import geomech_topo_primitives as gp  # noqa: E402


class TestGeomechTopoPrimitives(unittest.TestCase):
    """Regression and integrity tests for geomech_topo_primitives."""

    def test_p1_rsf_bounds(self) -> None:
        """Verify P1 returns a valid verdict and oracle minimax > 0.5."""
        r = gp.eval_p1_rsf_noisy_oracle(seed=42)
        self.assertIn(r["verdict"], ("SURVIVED", "FALSIFIED"))
        self.assertGreater(r["policies"]["oracle_regime"]["minimax_acc"], 0.5)

    def test_p5_h1_hollow_triangle(self) -> None:
        """Verify P5 detects a single hollow triangle filled in holdout."""
        r = gp.eval_p5_h1_homology_holdout(
            4,
            ["A", "B", "C", "D"],
            [(0, 1), (1, 2), (0, 2), (0, 3)],
            [(0, 1, 2)],
            seed=42,
        )
        self.assertEqual(r["n_hollow_h1_cycles"], 1)
        self.assertEqual(r["hollow_h1_hits"], 1)

    def test_p6_sperner_antichain(self) -> None:
        """Verify P6A reduces subsumed hyperedges to the minimal antichain."""
        r = gp.eval_p6_sperner_and_shear_faults(
            4,
            ["A", "B", "C", "D"],
            {"A": "L0", "B": "L0", "C": "L1", "D": "L1"},
            [(0, 1), (0, 1, 2), (0, 1, 3), (2, 3)],
            n_nulls=10,
            seed=42,
        )
        self.assertEqual(r["n_edges_minimal_antichain"], 2)

    def test_p7_deborah(self) -> None:
        """Verify P7 executes and returns a valid falsification verdict."""
        r = gp.eval_p7_deborah_vs_queue_cap(seed=42)
        self.assertIn(r["verdict"], ("SURVIVED", "FALSIFIED"))

    def test_evidence_integrity_zero_private_paths(self) -> None:
        """Verify frozen evidence JSON has no local paths and exact totals."""
        ev = ROOT / "evidence" / "geomech_topo_primitives_results.json"
        raw = ev.read_text(encoding="utf-8")
        self.assertNotIn("/home/", raw)
        d = json.loads(raw)
        self.assertEqual(len(d["scorecard"]), 8)
        self.assertEqual(
            d["primitives"]["P6"]["n_edges_minimal_antichain"], 111
        )
        self.assertAlmostEqual(
            d["primitives"]["P6"]["exact_unit_prop_retention"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
