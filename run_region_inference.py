"""One-click region-aware inference for the two quasi-experimental events.

Run from the project directory:

    python run_region_inference.py

The script runs the region-clustered standard error, the wild cluster bootstrap
and the exact region randomization test for Event 1 and Event 2, and it keeps a
cell-level clustered reference so the change in inference is visible. Results
are written to outputs/region_inference.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

import pandas as pd
import statsmodels.formula.api as smf

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.did.events import EVENT1, EVENT2  # noqa: E402
from arctic_agent.region_inference import (  # noqa: E402
    build_event_frame,
    run_event_inference,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"
WEBB_REP = 9999


def cell_level_reference(idx) -> dict:
    """Return the cell-clustered estimate that the manuscript used before."""
    df = idx.frame
    fit = smf.ols(
        "y ~ treatment + C(unit_id) + C(time)", data=df
    ).fit(cov_type="cluster", cov_kwds={"groups": df["unit_id"]})
    return {
        "att": float(fit.params["treatment"]),
        "cell_se": float(fit.bse["treatment"]),
        "p_value": float(fit.pvalues["treatment"]),
        "n_clusters": int(df["unit_id"].nunique()),
    }


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    panel = pd.read_parquet(PANEL_PATH)

    results = {}
    for event in (EVENT1, EVENT2):
        print("=" * 70)
        print("Region-aware inference:", event.key)
        print("=" * 70)

        idx = build_event_frame(panel, event)
        cell = cell_level_reference(idx)
        region = run_event_inference(panel, event, webb_rep=WEBB_REP)
        region["cell_level_reference"] = cell
        results[event.key] = region

        crve = region["region_crve"]
        rad = region["wild_cluster_bootstrap"]["rademacher"]["p_value"]
        webb = region["wild_cluster_bootstrap"]["webb6"]["p_value"]
        rand_p = region["region_randomization"]["p_value"]
        print("  observed ATT            :", round(region["observed_att"], 4))
        print(
            "  cell-level SE / p       :", round(cell["cell_se"], 4),
            "/", round(cell["p_value"], 4),
        )
        print(
            "  region CRVE SE / p      :", round(crve["region_se"], 4),
            "/", round(crve["p_value"], 4),
        )
        print("  WCR Rademacher p        :", round(rad, 4))
        print("  WCR Webb6 p             :", round(webb, 4))
        print(
            "  region randomization p  :", round(rand_p, 4),
            "(minimum", region["region_randomization"]["minimum_two_sided_p"], ")",
        )

    out_path = outputs / "region_inference.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "webb_rep": WEBB_REP,
        "events": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
