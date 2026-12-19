"""Unit tests for the covariate matching and reweighting module."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arctic_agent.matching import (  # noqa: E402
    ENV_COVARS,
    GEO_ENV_COVARS,
    fit_propensity,
    ipw_unit_weights,
    nearest_neighbor_pairs,
    pairs_to_unit_weights,
    run_matching_study,
    standardize,
    standardized_mean_differences,
    unit_pre_features,
    weighted_did_att,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


def make_panel() -> pd.DataFrame:
    """Tiny balanced panel with an implanted treated-post effect of one."""
    # Each unit carries distinct environment covariates so scaling is defined.
    units = [
        ("t1", 75.0, 15.0, True, 0.4, 0.5, 1.4),
        ("t2", 76.0, 16.0, True, 0.6, 0.7, 1.6),
        ("c1", 66.0, 7.0, False, 0.5, 0.6, 1.5),
        ("c2", 66.5, 8.0, False, 0.7, 0.8, 1.7),
    ]
    rows = []
    for unit_id, lat, lon, treated, u10, v10, swh in units:
        for post, day in ((False, "2018-01-31"), (True, "2020-01-31")):
            implanted = 1.0 if treated and post else 0.0
            rows.append(
                {
                    "unit_id": unit_id,
                    "date": pd.Timestamp(day),
                    "latitude": lat,
                    "longitude": lon,
                    "u10": u10,
                    "v10": v10,
                    "swh": swh,
                    "treated": treated,
                    "post": post,
                    "y": 10.0 + implanted,
                }
            )
    return pd.DataFrame(rows)


def balanced_features() -> pd.DataFrame:
    """Features whose treated and control distributions are identical."""
    return pd.DataFrame(
        {
            "unit_id": ["t1", "t2", "c1", "c2"],
            "treated": [True, True, False, False],
            "u10": [0.5, 0.7, 0.5, 0.7],
            "v10": [0.6, 0.8, 0.6, 0.8],
        }
    )


class FeatureTests(unittest.TestCase):
    def test_pre_features_complete(self) -> None:
        features = unit_pre_features(make_panel(), GEO_ENV_COVARS)
        self.assertEqual(len(features), 4)
        self.assertFalse(features[GEO_ENV_COVARS].isna().any().any())

    def test_standardize_zero_mean_unit_variance(self) -> None:
        features = unit_pre_features(make_panel(), GEO_ENV_COVARS)
        z = standardize(features, GEO_ENV_COVARS)
        for col in GEO_ENV_COVARS:
            self.assertTrue(np.isclose(z[col].mean(), 0.0, atol=1e-12))
            self.assertTrue(np.isclose(z[col].std(ddof=0), 1.0, atol=1e-12))

    def test_smd_zero_for_identical_distribution(self) -> None:
        features = balanced_features()
        smd = standardized_mean_differences(features, ENV_COVARS)
        for value in smd.values():
            self.assertTrue(np.isclose(value, 0.0, atol=1e-12))


class MatchingTests(unittest.TestCase):
    def test_pairs_and_caliper_flag(self) -> None:
        features = unit_pre_features(make_panel(), GEO_ENV_COVARS)
        wide = nearest_neighbor_pairs(features, GEO_ENV_COVARS, caliper=100.0)
        self.assertEqual(len(wide), 2)
        self.assertTrue(all(pair.within_caliper for pair in wide))
        self.assertTrue(all(pair.distance >= 0.0 for pair in wide))
        tight = nearest_neighbor_pairs(features, GEO_ENV_COVARS, caliper=0.0)
        self.assertFalse(any(pair.within_caliper for pair in tight))

    def test_weights_sum_to_treated_count(self) -> None:
        features = unit_pre_features(make_panel(), GEO_ENV_COVARS)
        pairs = nearest_neighbor_pairs(features, GEO_ENV_COVARS, caliper=100.0)
        weights = pairs_to_unit_weights(features, pairs)
        self.assertTrue(np.isclose(weights.sum(), 2.0))

    def test_weighted_did_recovers_implanted_effect(self) -> None:
        panel = make_panel()
        features = unit_pre_features(panel, GEO_ENV_COVARS)
        pairs = nearest_neighbor_pairs(features, GEO_ENV_COVARS, caliper=100.0)
        weights = pairs_to_unit_weights(features, pairs)
        att = weighted_did_att(panel, features, weights)
        self.assertTrue(np.isclose(att, 1.0, atol=1e-12))

    def test_geo_propensity_is_separated(self) -> None:
        features = unit_pre_features(make_panel(), GEO_ENV_COVARS)
        _, propensity = fit_propensity(features, GEO_ENV_COVARS)
        self.assertTrue(propensity.separated)

    def test_env_ipw_weights_finite(self) -> None:
        features = unit_pre_features(make_panel(), ENV_COVARS)
        weights, propensity = ipw_unit_weights(features, ENV_COVARS, trim=0.05)
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights >= 0.0).all())
        self.assertFalse(propensity.separated)


class FullStudyTests(unittest.TestCase):
    def test_real_panel_study_honest_support(self) -> None:
        panel = pd.read_parquet(PANEL_PATH)
        study = run_matching_study(panel)
        self.assertEqual(len(study.specs), 4)
        self.assertTrue(study.geo_propensity_separated)
        self.assertEqual(study.n_treated_units_missing_swh, 76)
        geo_spec = next(s for s in study.specs if s.specification == "nn_geo_env")
        # No treated unit finds a match inside the one-SD caliper.
        self.assertEqual(geo_spec.n_treated_within_caliper, 0)
        for spec in study.specs:
            self.assertTrue(np.isfinite(spec.weighted_att))


if __name__ == "__main__":
    unittest.main()
