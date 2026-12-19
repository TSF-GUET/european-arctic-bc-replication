"""One-click heterogeneous multi-agent study with cross-seed stability.

The script runs the five-agent population under perturbed contexts across a
fixed set of seeds, writes the structured study and comparison tables to the
outputs directory, and produces a code-driven four-panel figure. It is fully
offline and deterministic, because every numerical value comes from the
deterministic solver and black-carbon accounting.

Usage:
    python run_multiagent.py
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

from arctic_agent.multiagent import (  # noqa: E402
    FuelPriceSet,
    default_profiles,
    run_seed_study,
)
from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402

SEEDS = [2026 + 5 * i for i in range(10)]

# Short display labels for the five archetypes.
SHORT_LABELS = {
    "agent_tce": "TCE max.",
    "agent_risk": "Risk averse",
    "agent_capital": "Capital constr.",
    "agent_env": "Environmental",
    "agent_bc": "BC focused",
}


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


def write_tables(study, outputs: pathlib.Path) -> None:
    stability_path = outputs / "multiagent_stability.csv"
    with stability_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "agent_id", "archetype", "dominant_choice", "robustness",
            "choice_counts",
        ])
        for item in study.stability:
            writer.writerow([
                item.agent_id,
                item.archetype.value,
                item.dominant_choice.value,
                round(item.robustness, 4),
                json.dumps(item.choice_counts),
            ])

    cross_path = outputs / "multiagent_cross_seed.csv"
    with cross_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "agent_id", "speed_mean", "speed_std", "tce_mean", "tce_std",
            "bc_mean", "bc_std",
        ])
        for agent_id, summary in study.cross_seed.items():
            writer.writerow([
                agent_id,
                round(summary.speed_mean, 4),
                round(summary.speed_std, 4),
                round(summary.tce_mean, 2),
                round(summary.tce_std, 2),
                round(summary.bc_mean, 3),
                round(summary.bc_std, 3),
            ])

    shares_path = outputs / "multiagent_shares.csv"
    with shares_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fuel", "share_mean", "share_std"])
        for fuel in study.population_fuel_share_mean:
            writer.writerow([
                fuel,
                round(study.population_fuel_share_mean[fuel], 4),
                round(study.population_fuel_share_std[fuel], 4),
            ])
    print("Tables:", stability_path.name, cross_path.name, shares_path.name)


def make_figure(study, outputs: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    agent_ids = [s.agent_id for s in study.stability]
    labels = [SHORT_LABELS[a] for a in agent_ids]
    x = np.arange(len(agent_ids))
    colors = {"HSFO": "#1f6f8b", "VLSFO": "#c0843d", "MGO": "#4f8a52"}

    # Panel A: choice robustness.
    robust = [s.robustness for s in study.stability]
    bar_colors = [colors[s.dominant_choice.value] for s in study.stability]
    axes[0, 0].bar(x, robust, color=bar_colors)
    for i, value in enumerate(robust):
        axes[0, 0].text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0, 0].set_ylim(0, 1.12)
    axes[0, 0].set_ylabel("Share of seeds choosing dominant option")
    axes[0, 0].set_title("Choice robustness across seeds")

    # Panel B: population fuel shares with uncertainty.
    fuels = list(study.population_fuel_share_mean)
    means = [study.population_fuel_share_mean[f] for f in fuels]
    stds = [study.population_fuel_share_std[f] for f in fuels]
    bx = np.arange(len(fuels))
    axes[0, 1].bar(bx, means, yerr=stds, capsize=5,
                   color=[colors[f] for f in fuels])
    axes[0, 1].set_xticks(bx)
    axes[0, 1].set_xticklabels(fuels)
    axes[0, 1].set_ylim(0, 0.75)
    axes[0, 1].set_ylabel("Population share")
    axes[0, 1].set_title("Population fuel shares (mean ± std)")

    # Panel C: chosen speed per agent.
    speed_means = [study.cross_seed[a].speed_mean for a in agent_ids]
    speed_stds = [study.cross_seed[a].speed_std for a in agent_ids]
    axes[1, 0].bar(x, speed_means, yerr=speed_stds, capsize=4, color="#6a8caf")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, rotation=20, ha="right")
    axes[1, 0].set_ylabel("Chosen speed (knots)")
    axes[1, 0].set_title("Chosen speed per agent (mean ± std)")

    # Panel D: black carbon per agent.
    bc_means = [study.cross_seed[a].bc_mean for a in agent_ids]
    bc_stds = [study.cross_seed[a].bc_std for a in agent_ids]
    axes[1, 1].bar(x, bc_means, yerr=bc_stds, capsize=4, color="#8a6a57")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1, 1].set_ylabel("Black carbon (kg)")
    axes[1, 1].set_title("Black carbon per agent (mean ± std)")

    fig.tight_layout()
    fig.savefig(outputs / "fig10_multiagent.png", dpi=300, bbox_inches="tight")
    fig.savefig(outputs / "fig10_multiagent.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Figure: fig10_multiagent.png / .pdf")


def main() -> None:
    vessel, voyage, prices = build_context()
    profiles = default_profiles()
    print("Running multi-agent study across", len(SEEDS), "seeds ...")
    study = run_seed_study(
        profiles, vessel, voyage, SEEDS, prices=prices
    )

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    write_tables(study, outputs)
    make_figure(study, outputs)

    json_path = outputs / "multiagent_seed_study.json"
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seeds": SEEDS,
        "study": json.loads(study.model_dump_json()),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved:", json_path.name)

    print("\nStability summary:")
    for item in study.stability:
        print(
            f"  {SHORT_LABELS[item.agent_id]:14s} -> "
            f"{item.dominant_choice.value:5s} robustness {item.robustness:.2f}"
        )
    print("Population fuel shares (mean):", study.population_fuel_share_mean)


if __name__ == "__main__":
    main()
