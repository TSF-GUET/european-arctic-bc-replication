"""One-click real-event validation gate for the 2024 Arctic HFO ban (Event 2).

Run from the project directory:

    python run_event2_gate.py

The script rebuilds the real AIS panel with the Event-2 treatment date of
1 July 2024, estimates the observed ATT with two two-way fixed-effects
specifications and with an equal-weighted two-by-two rule, and it independently
simulates the HFO-ban fleet effect across frozen random seeds. It then runs the
non-bypassable gate. The observed estimate never enters the simulation, so the
simulated effect stays independent out-of-event evidence. Inference here is
still clustered at the cell level, while region-aware few-cluster inference is
handled separately and is not claimed in this script.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.did import PanelData, estimate_twfe  # noqa: E402
from arctic_agent.gate import GateConfig, evaluate_gate  # noqa: E402
from arctic_agent.policy import (  # noqa: E402
    ScenarioConfig,
    build_fleet,
    simulate_fleet,
)
from arctic_agent.robustness import add_region, att_two_by_two  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"
EVENT2_DATE = pd.Timestamp("2024-07-01")
SEEDS = (2026, 2031, 2036, 2041, 2046)
N_PER_GROUP = 30
ENV_CONTROLS = ["u10", "v10", "swh", "sic"]
GATE_CONFIG = GateConfig(tolerance=1.0)


def load_event2_panel() -> PanelData:
    """Reload the real panel and redefine every treatment flag for Event 2."""
    raw = pd.read_parquet(PANEL_PATH)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["post"] = raw["date"] >= EVENT2_DATE
    first_post_time = int(raw.loc[raw["post"], "time"].min())
    return PanelData(raw, event_time=first_post_time)


def hfo_ban_scenario() -> ScenarioConfig:
    """Return the frozen HFO-ban scenario in which HFO is no longer compliant."""
    return ScenarioConfig(
        name="03_hfo_ban",
        p_hsfo=450.0,
        p_vlsfo=600.0,
        p_mgo=700.0,
        scrubber_day_cost=2500.0,
        hfo_compliant=False,
        hfo_requires_scrubber=True,
    )


def simulate_hfo_ban() -> tuple[list[dict], float]:
    """Simulate the independent HFO-ban effect for every frozen seed."""
    scenario = hfo_ban_scenario()
    per_seed: list[dict] = []
    total = len(SEEDS)
    for i, seed in enumerate(SEEDS, start=1):
        fleet = build_fleet(n_per_group=N_PER_GROUP, base_seed=seed)
        effect = simulate_fleet(fleet, scenario)
        per_seed.append(
            {
                "seed": seed,
                "delta_sim": effect.delta_sim,
                "treated_pre_speed": effect.treated_pre_speed,
                "treated_post_speed": effect.treated_post_speed,
                "control_pre_speed": effect.control_pre_speed,
                "control_post_speed": effect.control_post_speed,
                "fleet_bc_reduction_percent": effect.fleet_bc_reduction_percent,
                "fuel_shares_post": effect.fuel_shares_post,
            }
        )
        print(f"\r  simulation progress {i}/{total} seeds", end="")
    print()
    mean_delta = float(
        sum(item["delta_sim"] for item in per_seed) / len(per_seed)
    )
    return per_seed, mean_delta


def _did_payload(result) -> dict:
    """Serialize a TWFE result with the fields the gate and reader need."""
    return {
        "att": result.att,
        "std_error": result.std_error,
        "p_value": result.p_value,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "n_obs": result.n_obs,
        "n_units": result.n_units,
        "n_periods": result.n_periods,
        "r_squared": result.r_squared,
    }


def run() -> dict:
    """Build the observed and simulated evidence, then evaluate every gate."""
    print("=" * 70)
    print("Event-2 real validation gate (2024 Arctic HFO ban)")
    print("=" * 70)

    panel = load_event2_panel()
    frame = panel.frame
    print("Observed panel:")
    print("  total rows      :", len(frame))
    print("  units           :", frame["unit_id"].nunique())
    print("  post rows/month :", int(frame["post"].sum()),
          "/", frame.loc[frame["post"], "date"].nunique())

    spec_a = estimate_twfe(panel)
    spec_b = estimate_twfe(panel, control_columns=ENV_CONTROLS)

    with_region = add_region(frame)
    att_2x2, cell_means = att_two_by_two(with_region)

    print("\nObserved ATT (cell-level clustered inference):")
    print("  TWFE spec A     :", round(spec_a.att, 4),
          "(SE", round(spec_a.std_error, 4), ") n =", spec_a.n_obs)
    print("  TWFE spec B     :", round(spec_b.att, 4),
          "(SE", round(spec_b.std_error, 4), ") n =", spec_b.n_obs)
    print("  2x2 equal weight:", round(att_2x2, 4))

    print("\nIndependent HFO-ban simulation:")
    per_seed, mean_delta = simulate_hfo_ban()
    print("  mean delta_sim  :", round(mean_delta, 4))

    # Mean-simulation gates. The two-by-two gate borrows the spec-A standard
    # error because the equal-weighted rule has no variance estimator of its
    # own, and both use the same full-sample treated and control cells.
    gate_a = evaluate_gate(
        observed=spec_a.att,
        observed_se=spec_a.std_error,
        simulated=mean_delta,
        config=GATE_CONFIG,
    )
    gate_b = evaluate_gate(
        observed=spec_b.att,
        observed_se=spec_b.std_error,
        simulated=mean_delta,
        config=GATE_CONFIG,
    )
    gate_2x2 = evaluate_gate(
        observed=att_2x2,
        observed_se=spec_a.std_error,
        simulated=mean_delta,
        config=GATE_CONFIG,
    )

    # Per-seed gates against the spec-A observed estimate, so the reader can
    # see whether the mean decision hides any single-seed pass.
    per_seed_gates = []
    for item in per_seed:
        gate = evaluate_gate(
            observed=spec_a.att,
            observed_se=spec_a.std_error,
            simulated=item["delta_sim"],
            config=GATE_CONFIG,
        )
        per_seed_gates.append(
            {
                "seed": item["seed"],
                "delta_sim": item["delta_sim"],
                "standardized_discrepancy": gate.standardized_discrepancy,
                "passed": gate.passed,
                "reason": gate.reason,
            }
        )

    print("\nGate results (frozen tolerance = 1.0 clustered standard error):")
    for label, gate in (
        ("spec A ", gate_a),
        ("spec B ", gate_b),
        ("2x2    ", gate_2x2),
    ):
        print(
            f"  {label}: passed =", gate.passed,
            "| discrepancy =", round(gate.standardized_discrepancy, 3),
        )
    print(
        "  seeds passing (spec A):",
        sum(1 for item in per_seed_gates if item["passed"]),
        "/", len(per_seed_gates),
    )

    post_frame = frame[frame["post"]]
    pre_frame = frame[~frame["post"]]
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "event_key": "hfo2024",
        "event_date": "2024-07-01",
        "cutoff_year": 2023,
        "tolerance": GATE_CONFIG.tolerance,
        "inference_level": "cell-level clustered (region-aware inference separate)",
        "panel": {
            "total_rows": int(len(frame)),
            "n_units": int(frame["unit_id"].nunique()),
            "n_treated_units": int(
                frame.loc[frame["treated"], "unit_id"].nunique()
            ),
            "n_control_units": int(
                frame.loc[~frame["treated"], "unit_id"].nunique()
            ),
            "n_periods": int(frame["date"].nunique()),
            "date_min": str(frame["date"].min().date()),
            "date_max": str(frame["date"].max().date()),
            "post_rows": int(len(post_frame)),
            "post_months": int(post_frame["date"].nunique()),
            "pre_rows": int(len(pre_frame)),
            "pre_months": int(pre_frame["date"].nunique()),
        },
        "observed": {
            "twfe_spec_a": _did_payload(spec_a),
            "twfe_spec_b": _did_payload(spec_b),
            "two_by_two": {
                "att": att_2x2,
                "cell_means": cell_means.model_dump(),
                "borrowed_std_error": spec_a.std_error,
            },
        },
        "simulation": {
            "scenario": hfo_ban_scenario().model_dump(),
            "n_per_group": N_PER_GROUP,
            "seeds": list(SEEDS),
            "mean_delta_sim": mean_delta,
            "per_seed": per_seed,
        },
        "gates": {
            "spec_a_mean_sim": gate_a.model_dump(),
            "spec_b_mean_sim": gate_b.model_dump(),
            "two_by_two_mean_sim": gate_2x2.model_dump(),
            "per_seed_spec_a": per_seed_gates,
        },
        "notes": [
            "The simulated HFO-ban path models the general fleet with no "
            "applicable exemption, while the real ban allows functional and "
            "construction-based reliefs and delayed compliance until 2029.",
            "A positive ATT marks a narrowing of the treated-control speed "
            "gap rather than an absolute acceleration.",
            "The black-carbon figures are conditional outputs under declared "
            "literature factors rather than measured emissions.",
        ],
    }
    return payload


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = run()
    out_path = outputs / "event2_gate.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
