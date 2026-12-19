"""One-click gate re-scaling and threshold sensitivity for both events.

Run from the project directory:

    python run_gate_sensitivity.py

The script independently re-simulates each policy effect, then evaluates the
non-bypassable gate under three frozen scales. The first scale is the original
cell-clustered standard error, the second is the region-clustered standard
error that matches the true assignment level, and the third is the absolute
observed effect. A grid of tolerances is applied to each scale so that the
release decision no longer rests on one undocumented threshold. The observed
estimate never enters the simulation. Results are written to
outputs/gate_sensitivity.json.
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
from arctic_agent.gate import GateConfig, evaluate_gate  # noqa: E402
from arctic_agent.policy import (  # noqa: E402
    ScenarioConfig,
    build_fleet,
    simulate_fleet,
)
from arctic_agent.region_inference import (  # noqa: E402
    build_event_frame,
    point_estimate,
    region_crve,
)

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"
TOLERANCES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
SEEDS = (2026, 2031, 2036, 2041, 2046)
N_PER_GROUP = 30


def event_scenario(event) -> ScenarioConfig:
    """Return the frozen scenario that matches each event's legal structure."""
    common = dict(
        p_hsfo=450.0,
        p_vlsfo=600.0,
        p_mgo=700.0,
        scrubber_day_cost=2500.0,
    )
    if event.key == "imo2020":
        return ScenarioConfig(
            name="02_imo2020_sulfur_cap",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            **common,
        )
    return ScenarioConfig(
        name="03_hfo_ban",
        hfo_compliant=False,
        hfo_requires_scrubber=True,
        **common,
    )


def simulate_event(event) -> dict:
    """Compute the independent simulated effect for every seed and the mean."""
    scenario = event_scenario(event)
    per_seed = []
    total = len(SEEDS)
    for i, seed in enumerate(SEEDS, start=1):
        fleet = build_fleet(n_per_group=N_PER_GROUP, base_seed=seed)
        effect = simulate_fleet(fleet, scenario)
        per_seed.append({"seed": seed, "delta_sim": effect.delta_sim})
        print(f"\r  {event.key} simulation {i}/{total}", end="")
    print()
    mean_delta = float(sum(item["delta_sim"] for item in per_seed) / len(per_seed))
    return {
        "scenario": scenario.model_dump(),
        "mean_delta_sim": mean_delta,
        "per_seed": per_seed,
    }


def cell_standard_error(idx) -> float:
    """Return the cell-clustered standard error on the same complete frame."""
    fit = smf.ols(
        "y ~ treatment + C(unit_id) + C(time)", data=idx.frame
    ).fit(cov_type="cluster", cov_kwds={"groups": idx.frame["unit_id"]})
    return float(fit.bse["treatment"])


def scale_gate(observed, scale_se, simulated, use_se) -> dict:
    """Evaluate the frozen tolerance-one gate under one chosen scale."""
    config = GateConfig(tolerance=1.0, scale_with_standard_error=use_se)
    gate = evaluate_gate(
        observed=observed,
        observed_se=scale_se,
        simulated=simulated,
        config=config,
    )
    return gate.model_dump()


def sensitivity_rows(discrepancy) -> list[dict]:
    """Apply the tolerance grid to one fixed discrepancy."""
    return [
        {"tolerance": tol, "passed": bool(discrepancy <= tol)}
        for tol in TOLERANCES
    ]


def analyze_event(panel, event) -> dict:
    """Build the observed and simulated evidence and every scale gate."""
    idx = build_event_frame(panel, event)
    point = point_estimate(idx)
    observed = point["att"]
    region_se = region_crve(idx)["region_se"]
    cell_se = cell_standard_error(idx)

    simulation = simulate_event(event)
    simulated = simulation["mean_delta_sim"]

    cell_gate = scale_gate(observed, cell_se, simulated, use_se=True)
    region_gate = scale_gate(observed, region_se, simulated, use_se=True)
    absolute_gate = scale_gate(observed, None, simulated, use_se=False)

    scales = {
        "cell_clustered_se": {
            "scale": cell_se,
            "discrepancy": cell_gate["standardized_discrepancy"],
            "gate_tolerance_one": cell_gate,
            "sensitivity": sensitivity_rows(
                cell_gate["standardized_discrepancy"]
            ),
        },
        "region_clustered_se": {
            "scale": region_se,
            "discrepancy": region_gate["standardized_discrepancy"],
            "gate_tolerance_one": region_gate,
            "sensitivity": sensitivity_rows(
                region_gate["standardized_discrepancy"]
            ),
        },
        "absolute_observed_effect": {
            "scale": absolute_gate["scale"],
            "discrepancy": absolute_gate["standardized_discrepancy"],
            "gate_tolerance_one": absolute_gate,
            "sensitivity": sensitivity_rows(
                absolute_gate["standardized_discrepancy"]
            ),
        },
    }

    # Per-seed gates under the region scale, so no single seed is hidden.
    per_seed_region = []
    for item in simulation["per_seed"]:
        gate = evaluate_gate(
            observed=observed,
            observed_se=region_se,
            simulated=item["delta_sim"],
            config=GateConfig(tolerance=1.0),
        )
        per_seed_region.append(
            {
                "seed": item["seed"],
                "delta_sim": item["delta_sim"],
                "discrepancy": gate.standardized_discrepancy,
                "passed": gate.passed,
            }
        )

    return {
        "event_key": event.key,
        "event_date": event.event_date,
        "observed_att": observed,
        "simulation": simulation,
        "scales": scales,
        "per_seed_region_clustered_se": per_seed_region,
    }


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    panel = pd.read_parquet(PANEL_PATH)

    results = {}
    for event in (EVENT1, EVENT2):
        print("=" * 70)
        print("Gate re-scaling and sensitivity:", event.key)
        print("=" * 70)
        result = analyze_event(panel, event)
        results[event.key] = result
        for name, info in result["scales"].items():
            print(
                f"  {name:24s} discrepancy =",
                round(info["discrepancy"], 3),
                "| passed at tolerance 1.0:",
                info["gate_tolerance_one"]["passed"],
            )
        print(
            "  region-scale seeds passing:",
            sum(1 for item in result["per_seed_region_clustered_se"] if item["passed"]),
            "/", len(result["per_seed_region_clustered_se"]),
        )

    out_path = outputs / "gate_sensitivity.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "tolerances": list(TOLERANCES),
        "events": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
