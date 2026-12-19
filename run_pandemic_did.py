"""One-click pandemic-stratified difference in differences (R1-C4).

Run from the project directory:

    python run_pandemic_did.py

The script separates the 2020 sulfur cap from the COVID-19 pandemic. It uses
the pre-pandemic months of January and February as a clean window, refits the
two-way fixed-effects model after the acute pandemic window is dropped, and
adds a pandemic interaction in a full-sample regression. The output is saved
to outputs/pandemic_did.json.

The honest finding is twofold. The pre-pandemic window shows no positive
immediate effect, while the pooled positive association survives the exclusion
of the pandemic and the pandemic differential is not significant.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.pandemic_did import run_pandemic_study  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"


def run() -> dict:
    """Build the pandemic-stratified report and print every estimate."""
    print("=" * 70)
    print("Pandemic-stratified difference in differences (R1-C4)")
    print("=" * 70)

    panel = pd.read_parquet(PANEL_PATH)
    report = run_pandemic_study(panel)
    print("Sulfur date:", report.sulfur_date)
    print("Pandemic window:", report.pandemic_window)

    print("\nEstimates:")
    for estimate in (
        report.pre_pandemic_multi_baseline,
        report.pre_pandemic_2019_only,
        report.exclude_pandemic_window,
        report.interaction_sulfur,
        report.interaction_pandemic,
    ):
        print(
            "  %-32s %-9s ATT %7.4f  SE %6.4f  p %6.4f  n=%d"
            % (
                estimate.specification,
                estimate.coefficient,
                estimate.att,
                estimate.std_error,
                estimate.p_value,
                estimate.n_obs,
            )
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reviewer_point": "R1-C4",
        "report": report.model_dump(),
        "notes": [
            "The pre-pandemic window of January-February 2020 isolates the "
            "cap before the regional COVID-19 shock arrived.",
            "A positive ATT marks a narrowing of the treated-control speed "
            "gap rather than an absolute acceleration.",
            "The pooled association survives pandemic exclusion, yet the "
            "pre-pandemic window shows no immediate positive effect.",
        ],
    }
    return payload


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = run()
    out_path = outputs / "pandemic_did.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
