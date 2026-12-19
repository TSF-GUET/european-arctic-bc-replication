"""Unit tests for the empirical MMSI fleet-composition decomposition."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from arctic_agent.composition import (  # noqa: E402
    _prepare_role,
    decompose_role,
)

P0 = pd.Timestamp("2019-01-31")
P1 = pd.Timestamp("2020-01-31")


def _row(unit, role, period, mmsi, count, total):
    return {
        "unit_id": unit,
        "role": role,
        "period": period,
        "mmsi": mmsi,
        "n_messages": count,
        "speed_sum": float(total),
        "speed_count": count,
    }


def make_pre_stats():
    return pd.DataFrame([
        _row("A", "treated", P0, 1, 10, 80),
        _row("A", "treated", P0, 2, 10, 90),
        _row("A", "treated", P0, 3, 20, 100),
        _row("B", "control", P0, 1, 20, 200),
        _row("B", "control", P0, 2, 20, 240),
    ])


def make_post_stats():
    return pd.DataFrame([
        _row("A", "treated", P1, 1, 10, 84),
        _row("A", "treated", P1, 2, 30, 300),
        _row("A", "treated", P1, 4, 10, 120),
        _row("B", "control", P1, 1, 20, 198),
        _row("B", "control", P1, 2, 20, 236),
    ])


class PrepareRoleTests(unittest.TestCase):
    def test_within_cell_weights_sum_to_one(self):
        rows, cells = _prepare_role("treated", make_pre_stats())
        weight_sum = rows.groupby(["unit_id", "period"])["weight"].sum()
        for value in weight_sum:
            self.assertAlmostEqual(value, 1.0, places=10)
        self.assertEqual(len(cells), 1)

    def test_ignores_rows_without_speed(self):
        stats = make_pre_stats()
        stats.loc[len(stats)] = _row("A", "treated", P0, 9, 0, 0)
        rows, _ = _prepare_role("treated", stats)
        self.assertNotIn(9, set(rows["mmsi"]))


class EqualWeightTests(unittest.TestCase):
    def test_cell_month_equal_weight_not_message_weight(self):
        # One high-traffic cell at speed 10 and one low-traffic cell at speed 4.
        stats = pd.DataFrame([
            _row("A", "control", P0, 1, 100, 1000),
            _row("B", "control", P0, 2, 1, 4),
        ])
        decomposition = decompose_role("control", stats, stats)
        self.assertAlmostEqual(decomposition.pre_mean, 7.0, places=9)


class DecomposeRoleTests(unittest.TestCase):
    def test_additive_components(self):
        for role in ("treated", "control"):
            d = decompose_role(role, make_pre_stats(), make_post_stats())
            reconstructed = (
                d.within + d.composition + d.interaction
            )
            self.assertAlmostEqual(reconstructed, d.change, places=9)

    def test_turnover_counts(self):
        d = decompose_role(
            "treated", make_pre_stats(), make_post_stats()
        )
        self.assertEqual(d.n_stayers, 2)
        self.assertEqual(d.n_entrants, 1)
        self.assertEqual(d.n_exiters, 1)

    def test_pre_mean_matches_hand_calculation(self):
        # Cell A speeds are 8, 9 and 5, weighted inside the cell by reports.
        d = decompose_role(
            "treated", make_pre_stats(), make_post_stats()
        )
        expected_cell_mean = (80 + 90 + 100) / 40
        self.assertAlmostEqual(d.pre_mean, expected_cell_mean, places=9)


if __name__ == "__main__":
    unittest.main()
