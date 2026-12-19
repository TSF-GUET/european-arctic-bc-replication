"""Tests for region-aware few-cluster inference."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.did.events import EVENT1, EVENT2  # noqa: E402
from arctic_agent.region_inference import (  # noqa: E402
    build_event_frame,
    point_estimate,
    region_crve,
    region_randomization,
    run_event_inference,
    wcr_rademacher,
    wcr_webb,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


class RegionInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.panel = pd.read_parquet(PANEL_PATH)
        cls.idx1 = build_event_frame(cls.panel, EVENT1)
        cls.idx2 = build_event_frame(cls.panel, EVENT2)

    def test_point_estimate_matches_dummy_regression(self) -> None:
        for idx in (self.idx1, self.idx2):
            point = point_estimate(idx)
            fit = smf.ols(
                "y ~ treatment + C(unit_id) + C(time)", data=idx.frame
            ).fit()
            self.assertTrue(
                np.isclose(point["att"], fit.params["treatment"], atol=1e-6)
            )

    def test_region_crve_se_exceeds_cell_clustering(self) -> None:
        for idx in (self.idx1, self.idx2):
            crve = region_crve(idx)
            cell_fit = smf.ols(
                "y ~ treatment + C(unit_id) + C(time)", data=idx.frame
            ).fit(cov_type="cluster", cov_kwds={"groups": idx.frame["unit_id"]})
            self.assertGreater(crve["region_se"], cell_fit.bse["treatment"])
            self.assertEqual(crve["n_clusters"], 4)

    def test_rademacher_enumeration_is_symmetric(self) -> None:
        for idx in (self.idx1, self.idx2):
            point = point_estimate(idx)
            report = wcr_rademacher(idx, point, point["att"])
            betas = np.asarray(report["bootstrap_att"])
            self.assertEqual(report["n_sign_vectors"], 16)
            self.assertEqual(len(betas), 16)
            # Every bootstrap statistic has a sign-flipped counterpart.
            self.assertTrue(np.allclose(np.sort(betas), np.sort(-betas)))
            self.assertTrue(0.0 <= report["p_value"] <= 1.0)

    def test_webb_is_reproducible_and_bounded(self) -> None:
        point = point_estimate(self.idx1)
        first = wcr_webb(self.idx1, point, point["att"], 299, seed=7)
        second = wcr_webb(self.idx1, point, point["att"], 299, seed=7)
        self.assertEqual(first["p_value"], second["p_value"])
        self.assertEqual(first["n_rep"], 299)
        self.assertTrue(0.0 <= first["p_value"] <= 1.0)
        self.assertGreater(first["bootstrap_att_std"], 0.0)

    def test_region_randomization_exact_combinations(self) -> None:
        report = region_randomization(self.idx1)
        self.assertEqual(report["n_combinations"], 6)
        self.assertEqual(report["minimum_two_sided_p"], round(1 / 6, 4))
        observed = [a for a in report["per_assignment"] if a["is_observed"]]
        self.assertEqual(len(observed), 1)
        self.assertTrue(
            np.isclose(report["observed_att"], observed[0]["att"], atol=1e-9)
        )
        self.assertTrue(0.0 <= report["p_value"] <= 1.0)

    def test_full_run_has_all_components(self) -> None:
        report = run_event_inference(self.panel, EVENT2, webb_rep=199, seed=3)
        self.assertEqual(report["event_key"], "hfo2024")
        self.assertEqual(report["n_regions"], 4)
        self.assertIn("region_crve", report)
        self.assertIn("rademacher", report["wild_cluster_bootstrap"])
        self.assertIn("webb6", report["wild_cluster_bootstrap"])
        self.assertIn("region_randomization", report)
        self.assertEqual(len(report["region_unit_counts"]), 4)


if __name__ == "__main__":
    unittest.main()
