"""One-click covariate matching and reweighting for port versus open-sea units.

Run from the project directory:

    python run_matching.py

The script addresses the concern that treated port cells and open-sea control
cells are not obviously comparable. It builds unit-level pre-event features,
applies nearest-neighbor matching and inverse-probability weighting, and reports
covariate balance together with the weighted difference in differences. The
full covariate set keeps the coordinates, while the environment-only set drops
them, and a complete-case specification adds significant wave height.

The honest finding is limited common support. Latitude does not overlap across
the groups, so the full-set propensity score is separated and no treated unit
matches inside the one-standard-deviation caliper. The estimates across the
specifications are therefore reported as a sensitivity range rather than as a
single identified effect.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.matching import run_matching_study  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"
CALIPER = 1.0
TRIM = 0.01


def run() -> dict:
    """Build the matching study and print the common-support diagnosis."""
    print("=" * 70)
    print("Port versus open-sea matching and reweighting (R1-C2)")
    print("=" * 70)

    panel = pd.read_parquet(PANEL_PATH)
    print("Panel units:", panel["unit_id"].nunique())

    study = run_matching_study(panel, caliper=CALIPER, trim=TRIM)
    print(
        "Treated units:", study.n_treated_units,
        "| control units:", study.n_control_units,
    )
    print(
        "Treated units with no wave observation:",
        study.n_treated_units_missing_swh,
    )
    print("Full-set propensity separated:", study.geo_propensity_separated)

    print("\nSpecifications:")
    for spec in study.specs:
        print(f"\n  {spec.specification} ({spec.method})")
        print("    controls used            :", spec.n_controls_used)
        print("    treated within caliper  :", spec.n_treated_within_caliper)
        print(
            "    nearest distance min/med/max: %.3f / %.3f / %.3f"
            % (
                spec.nearest_distance_min,
                spec.nearest_distance_median,
                spec.nearest_distance_max,
            )
        )
        print("    weighted ATT            : %.4f" % spec.weighted_att)
        for entry in spec.balance:
            print(
                "    SMD %-9s before %6.3f  after %6.3f"
                % (entry.covariate, entry.smd_before, entry.smd_after)
            )

    atts = [spec.weighted_att for spec in study.specs]
    print(
        "\nWeighted ATT range across specifications: %.3f to %.3f"
        % (min(atts), max(atts))
    )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reviewer_point": "R1-C2",
        "caliper": CALIPER,
        "trim": TRIM,
        "study": study.model_dump(),
        "att_range": [float(min(atts)), float(max(atts))],
        "notes": [
            "Latitude does not overlap across treated and control units, so "
            "the full-set propensity score is perfectly separated.",
            "A positive ATT marks a narrowing of the treated-control speed "
            "gap rather than an absolute acceleration.",
            "The wide ATT range shows that the estimate is sensitive to the "
            "comparability assumption, which supports a cautious reading.",
        ],
    }
    return payload


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = run()
    out_path = outputs / "matching.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
