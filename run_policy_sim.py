"""One-click policy simulation over a heterogeneous Arctic fleet.

Run from the project directory:
    python run_policy_sim.py

The script builds the fleet from fixed structural priors, runs a grid of policy
and market scenarios across several seeds, evaluates the validation gate for the
calibration event, and writes the grid, the summary and code-driven figures to
outputs. The observed estimate never enters the simulation, and it is used only
by the gate, so the simulated effect stays independent evidence.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent.gate import GateConfig, evaluate_gate  # noqa: E402
from arctic_agent.policy import (  # noqa: E402
    ScenarioConfig,
    build_fleet,
    simulate_fleet,
)

# Observed calibration event (IMO 2020). The gate reads these values, while the
# simulation never does.
OBSERVED_DELTA = 0.6556328028120169
OBSERVED_SE = 0.12458468074213344
SEEDS = (2026, 2031, 2036, 2041, 2046)
N_PER_GROUP = 30


def default_scenarios() -> list[ScenarioConfig]:
    """Return the frozen policy and market scenario grid."""
    base = dict(
        p_hsfo=450.0,
        p_vlsfo=600.0,
        p_mgo=700.0,
        scrubber_day_cost=2500.0,
    )
    return [
        ScenarioConfig(
            name="01_no_policy",
            hfo_compliant=True,
            hfo_requires_scrubber=False,
            **base,
        ),
        ScenarioConfig(
            name="02_imo2020_sulfur_cap",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            **base,
        ),
        ScenarioConfig(
            name="03_hfo_ban",
            hfo_compliant=False,
            hfo_requires_scrubber=True,
            **base,
        ),
        ScenarioConfig(
            name="04_sulfur_bctax2",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            bc_tax_per_kg=2.0,
            **base,
        ),
        ScenarioConfig(
            name="05_sulfur_bctax5",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            bc_tax_per_kg=5.0,
            **base,
        ),
        ScenarioConfig(
            name="06_sulfur_bctax10",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            bc_tax_per_kg=10.0,
            **base,
        ),
        ScenarioConfig(
            name="07_high_bunker",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            p_hsfo=562.5,
            p_vlsfo=750.0,
            p_mgo=875.0,
            scrubber_day_cost=2500.0,
        ),
        ScenarioConfig(
            name="08_low_bunker",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            p_hsfo=360.0,
            p_vlsfo=480.0,
            p_mgo=560.0,
            scrubber_day_cost=2500.0,
        ),
        ScenarioConfig(
            name="09_freight_downturn",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            freight_multiplier=0.8,
            **base,
        ),
        ScenarioConfig(
            name="10_freight_boom",
            hfo_compliant=True,
            hfo_requires_scrubber=True,
            freight_multiplier=1.25,
            **base,
        ),
    ]


def run_grid() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run every scenario across every seed and return the grid and summary."""
    scenarios = default_scenarios()
    rows: list[dict] = []
    total = len(SEEDS) * len(scenarios)
    done = 0
    for seed in SEEDS:
        fleet = build_fleet(n_per_group=N_PER_GROUP, base_seed=seed)
        for scenario in scenarios:
            effect = simulate_fleet(fleet, scenario)
            rows.append(
                {
                    "seed": seed,
                    "scenario": effect.scenario,
                    "delta_sim": effect.delta_sim,
                    "treated_pre_speed": effect.treated_pre_speed,
                    "treated_post_speed": effect.treated_post_speed,
                    "control_pre_speed": effect.control_pre_speed,
                    "control_post_speed": effect.control_post_speed,
                    "treated_post_bc": effect.treated_post_bc,
                    "control_post_bc": effect.control_post_bc,
                    "fleet_bc_reduction_percent": effect.fleet_bc_reduction_percent,
                    "fuel_shares_post": json.dumps(effect.fuel_shares_post),
                }
            )
            done += 1
            print(f"\r  progress {done}/{total} scenarios", end="")
    print()

    grid = pd.DataFrame(rows)
    summary = (
        grid.groupby("scenario")
        .agg(
            delta_sim_mean=("delta_sim", "mean"),
            delta_sim_std=("delta_sim", "std"),
            bc_reduction_mean=("fleet_bc_reduction_percent", "mean"),
            bc_reduction_std=("fleet_bc_reduction_percent", "std"),
            treated_post_speed=("treated_post_speed", "mean"),
            control_post_speed=("control_post_speed", "mean"),
        )
        .reset_index()
    )
    return grid, summary, {}


def evaluate_calibration_gate(grid: pd.DataFrame) -> dict:
    """Evaluate the gate for the calibration scenario across all seeds."""
    config = GateConfig(tolerance=1.0)
    calibration = grid[grid["scenario"] == "02_imo2020_sulfur_cap"]
    per_seed = []
    for _, row in calibration.iterrows():
        gate = evaluate_gate(
            observed=OBSERVED_DELTA,
            observed_se=OBSERVED_SE,
            simulated=row["delta_sim"],
            config=config,
        )
        per_seed.append(
            {
                "seed": int(row["seed"]),
                "delta_sim": row["delta_sim"],
                "standardized_discrepancy": gate.standardized_discrepancy,
                "passed": gate.passed,
                "reason": gate.reason,
            }
        )
    mean_delta = float(calibration["delta_sim"].mean())
    mean_gate = evaluate_gate(
        observed=OBSERVED_DELTA,
        observed_se=OBSERVED_SE,
        simulated=mean_delta,
        config=config,
    )
    return {
        "tolerance": config.tolerance,
        "observed_delta": OBSERVED_DELTA,
        "observed_se": OBSERVED_SE,
        "mean_delta_sim": mean_delta,
        "mean_gate": mean_gate.model_dump(),
        "seeds_passing": sum(1 for item in per_seed if item["passed"]),
        "seeds_total": len(per_seed),
        "per_seed": per_seed,
    }


def make_figures(grid: pd.DataFrame, summary: pd.DataFrame, outputs: pathlib.Path):
    """Build the four-panel code-driven figure and save PNG and PDF."""
    names = summary["scenario"].tolist()
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.errorbar(
        x,
        summary["delta_sim_mean"],
        yerr=summary["delta_sim_std"],
        fmt="o-",
        color="#1f5f8b",
        capsize=3,
        label="Simulated DiD",
    )
    ax.axhline(OBSERVED_DELTA, color="#c0392b", ls="--", label="Observed delta")
    ax.axhspan(
        OBSERVED_DELTA - OBSERVED_SE,
        OBSERVED_DELTA + OBSERVED_SE,
        color="#c0392b",
        alpha=0.12,
        label="+/- 1 SE band",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Speed effect (knots)")
    ax.set_title("(a) Simulated vs observed speed effect")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.errorbar(
        x,
        summary["bc_reduction_mean"],
        yerr=summary["bc_reduction_std"],
        fmt="s-",
        color="#2e7d32",
        capsize=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Fleet black-carbon reduction (%)")
    ax.set_title("(b) Fleet black-carbon reduction")

    ax = axes[1, 0]
    cal = grid[grid["scenario"] == "02_imo2020_sulfur_cap"].mean(numeric_only=True)
    labels = ("Treated pre", "Treated post", "Control pre", "Control post")
    values = (
        cal["treated_pre_speed"],
        cal["treated_post_speed"],
        cal["control_pre_speed"],
        cal["control_post_speed"],
    )
    bars = ax.bar(labels, values, color=["#9dc3e6", "#1f5f8b", "#c8e6c9", "#2e7d32"])
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.1,
            f"{value:.2f}",
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("Mean speed (knots)")
    ax.set_title("(c) Group speeds under the sulfur cap")
    ax.tick_params(axis="x", labelsize=8)

    ax = axes[1, 1]
    fuel_keys = sorted(
        {
            key
            for raw in grid["fuel_shares_post"]
            for key in json.loads(raw).keys()
        }
    )
    bottom = np.zeros(len(names))
    colors = plt.cm.tab10(np.linspace(0, 1, len(fuel_keys)))
    for color, key in zip(colors, fuel_keys):
        heights = []
        for name in names:
            shares = json.loads(
                grid[grid["scenario"] == name]["fuel_shares_post"].iloc[0]
            )
            heights.append(shares.get(key, 0.0))
        ax.bar(x, heights, bottom=bottom, label=key, color=color)
        bottom += np.array(heights)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Post-policy fuel share")
    ax.set_ylim(0, 1)
    ax.set_title("(d) Post-policy fuel adoption")
    ax.legend(fontsize=7)

    fig.tight_layout()
    png = outputs / "fig7_policy_simulation.png"
    pdf = outputs / "fig7_policy_simulation.pdf"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return png, pdf


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    print("=" * 70)
    print("Policy simulation over the heterogeneous fleet")
    print("=" * 70)
    grid, summary, _ = run_grid()

    grid_path = outputs / "policy_sim_grid.csv"
    grid.to_csv(grid_path, index=False)
    summary_path = outputs / "policy_sim_summary.csv"
    summary.to_csv(summary_path, index=False)

    gate_report = evaluate_calibration_gate(grid)
    print("\nCalibration gate (IMO 2020 sulfur cap):")
    print("  mean delta_sim :", round(gate_report["mean_delta_sim"], 4))
    print("  observed delta :", round(gate_report["observed_delta"], 4))
    print(
        "  discrepancy SE :",
        round(gate_report["mean_gate"]["standardized_discrepancy"], 3),
    )
    print(
        "  gate passed    :",
        gate_report["mean_gate"]["passed"],
        f"({gate_report['seeds_passing']}/{gate_report['seeds_total']} seeds)",
    )

    report_path = outputs / "policy_sim_gate.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_per_group": N_PER_GROUP,
        "seeds": list(SEEDS),
        "gate": gate_report,
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fig_paths = make_figures(grid, summary, outputs)

    print("\nOutputs:")
    for path in (grid_path, summary_path, report_path, *fig_paths):
        print("  -", path)


if __name__ == "__main__":
    main()
