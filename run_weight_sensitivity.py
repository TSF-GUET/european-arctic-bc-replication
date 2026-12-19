"""One-click weight-sensitivity study for the multi-agent module.

The script scans the black-carbon weight and the scrubber penalty, maps the
two-dimensional decision region, and measures how the population shares respond
to a global perturbation of the declared weights. It writes a machine-readable
output, comparison tables and a code-driven figure. The whole study is offline
and deterministic.

Usage:
    python run_weight_sensitivity.py
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from arctic_agent.multiagent import FuelPriceSet  # noqa: E402
from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402
from arctic_agent.weight_sensitivity import (  # noqa: E402
    DEFAULT_BC_GRID,
    DEFAULT_PENALTY_GRID,
    baseline_evaluations,
    run_weight_sensitivity,
)

FUEL_COLORS = {"HSFO": "#1f6f8b", "VLSFO": "#c0843d", "MGO": "#4f8a52"}
FUEL_CODE = {"HSFO": 0, "VLSFO": 1, "MGO": 2}


def build_context():
    vessel = VesselParams(
        name="baseline",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000,
        v_min=8.0,
        v_max=15.5,
    )
    voyage = VoyageParams(
        distance_nm=8000,
        port_days=4,
        port_canal_fee=150000,
        freight_revenue=1200000,
    )
    prices = FuelPriceSet(hsfo=450.0, vlsfo=600.0, mgo=700.0)
    return vessel, voyage, prices


def make_figure(result, evaluations, outputs: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))

    # Panel A: utility curves against the black-carbon weight.
    bc_axis = np.linspace(0, 400, 200)
    for option in evaluations:
        fuel = option.fuel.value
        utility = option.tce_per_day - bc_axis * option.total_bc_kg
        axes[0, 0].plot(bc_axis, utility, label=fuel,
                        color=FUEL_COLORS[fuel])
    axes[0, 0].set_xlabel("Black-carbon weight (USD/kg)")
    axes[0, 0].set_ylabel("Utility (penalty = 0)")
    axes[0, 0].set_title("Utility vs black-carbon weight")
    axes[0, 0].legend(frameon=False)

    # Panel B: utility curves against the scrubber penalty.
    penalty_axis = np.linspace(0, 4000, 200)
    for option in evaluations:
        fuel = option.fuel.value
        scrub_term = np.where(
            option.requires_scrubber, penalty_axis, 0.0
        )
        utility = option.tce_per_day - scrub_term
        axes[0, 1].plot(penalty_axis, utility, label=fuel,
                        color=FUEL_COLORS[fuel])
    axes[0, 1].set_xlabel("Scrubber penalty (USD/day)")
    axes[0, 1].set_ylabel("Utility (BC weight = 0)")
    axes[0, 1].set_title("Utility vs scrubber penalty")
    axes[0, 1].legend(frameon=False)

    # Panel C: two-dimensional decision region.
    joint = result.joint_grid
    matrix = np.zeros((len(joint.scrubber_penalties), len(joint.bc_weights)))
    for point in joint.points:
        row = joint.scrubber_penalties.index(point.scrubber_penalty)
        col = joint.bc_weights.index(point.bc_weight)
        matrix[row, col] = FUEL_CODE[point.chosen_fuel]
    cmap = matplotlib.colors.ListedColormap(
        [FUEL_COLORS[f] for f in ["HSFO", "VLSFO", "MGO"]]
    )
    image = axes[1, 0].imshow(
        matrix,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=0,
        vmax=2,
        extent=[
            min(joint.bc_weights), max(joint.bc_weights),
            min(joint.scrubber_penalties), max(joint.scrubber_penalties),
        ],
    )
    axes[1, 0].set_xlabel("Black-carbon weight (USD/kg)")
    axes[1, 0].set_ylabel("Scrubber penalty (USD/day)")
    axes[1, 0].set_title("Decision region")
    handles = [
        matplotlib.patches.Patch(color=FUEL_COLORS[f], label=f)
        for f in ["HSFO", "VLSFO", "MGO"]
    ]
    axes[1, 0].legend(handles=handles, frameon=False, loc="upper right")

    # Panel D: population shares under global scaling.
    scaling = result.share_sensitivity
    factors = [p.scaling_factor for p in scaling.points]
    fuels = sorted(scaling.share_ranges)
    x = np.arange(len(factors))
    width = 0.25
    for i, fuel in enumerate(fuels):
        values = [
            point.fuel_shares.get(fuel, 0.0) for point in scaling.points
        ]
        axes[1, 1].bar(x + (i - 1) * width, values, width, label=fuel,
                       color=FUEL_COLORS[fuel])
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([f"{f:.2f}x" for f in factors])
    axes[1, 1].set_ylabel("Population share")
    axes[1, 1].set_xlabel("Global weight scaling")
    axes[1, 1].set_title("Shares under weight perturbation")
    axes[1, 1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(outputs / "fig13_weight_sensitivity.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(outputs / "fig13_weight_sensitivity.pdf",
                bbox_inches="tight")
    plt.close(fig)


def write_tables(result, outputs: pathlib.Path) -> None:
    grid_path = outputs / "weight_sensitivity_joint_grid.csv"
    with grid_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "bc_weight", "scrubber_penalty", "chosen_fuel", "chosen_utility",
        ])
        for point in result.joint_grid.points:
            writer.writerow([
                point.bc_weight, point.scrubber_penalty,
                point.chosen_fuel, point.chosen_utility,
            ])

    share_path = outputs / "weight_sensitivity_shares.csv"
    with share_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scaling_factor", "fuel", "share"])
        for point in result.share_sensitivity.points:
            for fuel, share in sorted(point.fuel_shares.items()):
                writer.writerow([point.scaling_factor, fuel, share])


def main() -> None:
    vessel, voyage, prices = build_context()
    result = run_weight_sensitivity(
        vessel, voyage, prices, DEFAULT_BC_GRID, DEFAULT_PENALTY_GRID
    )
    evaluations = baseline_evaluations(vessel, voyage, prices)

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    write_tables(result, outputs)
    make_figure(result, evaluations, outputs)

    json_path = outputs / "weight_sensitivity.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "result": json.loads(result.model_dump_json()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("BC scan fuels:", result.bc_scan.fuels_observed)
    print("Penalty scan fuels:", result.penalty_scan.fuels_observed)
    print("Share ranges:", result.share_sensitivity.share_ranges)
    print("Saved:", json_path.name, "fig13_weight_sensitivity.png/.pdf")


if __name__ == "__main__":
    main()
