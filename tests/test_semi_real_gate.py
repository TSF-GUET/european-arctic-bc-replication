"""Unit tests for the semi-realistic validation-gate benchmark."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402
from arctic_agent.semi_real_gate import (  # noqa: E402
    SemiRealConfig,
    build_semi_real_panel,
    run_semi_real_gate,
    solver_speed_change,
)


def make_vessel() -> VesselParams:
    return VesselParams(
        name="baseline", v_design=14.5, f_design=30.0, f_aux=1.2,
        dwt=60000, v_min=8.0, v_max=15.5,
    )


def make_voyage() -> VoyageParams:
    return VoyageParams(
        distance_nm=8000, port_days=4, port_canal_fee=150000,
        freight_revenue=1200000,
    )


def make_real_control() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for unit_index in range(20):
        base = rng.normal(10.0, 1.5)
        for day in ("2016-01-31", "2017-01-31", "2018-01-31"):
            rows.append(
                {
                    "unit_id": f"real{unit_index:03d}",
                    "date": pd.Timestamp(day),
                    "treated": False,
                    "y": base + rng.normal(0.0, 1.0),
                }
            )
    return pd.DataFrame(rows)


class SolverSpeedChangeTests(unittest.TestCase):
    def test_higher_price_reduces_speed(self):
        change = solver_speed_change(
            make_vessel(), make_voyage(), SemiRealConfig()
        )
        self.assertLess(change, 0.0)


class BuildPanelTests(unittest.TestCase):
    def test_panel_uses_all_real_units(self):
        config = SemiRealConfig()
        panel, truth = build_semi_real_panel(
            make_real_control(), make_vessel(), make_voyage(), config
        )
        self.assertEqual(panel.n_units, 20)
        self.assertLess(truth, 0.0)
        self.assertEqual(panel.n_periods, 2)


class RunSemiRealGateTests(unittest.TestCase):
    def test_correct_passes_and_misspecified_blocks(self):
        study = run_semi_real_gate(
            make_real_control(),
            make_vessel(),
            make_voyage(),
            SemiRealConfig(),
        )
        self.assertTrue(study.correct_gate.passed)
        self.assertFalse(study.misspecified_gate.passed)
        self.assertLessEqual(
            study.correct_gate.standardized_discrepancy,
            study.correct_gate.tolerance,
        )
        self.assertGreater(
            study.misspecified_gate.standardized_discrepancy,
            study.misspecified_gate.tolerance,
        )


if __name__ == "__main__":
    unittest.main()
