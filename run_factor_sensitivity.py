"""Run the emission-factor sensitivity analysis on the reference vessel.

The reference vessel, voyage and the fixed sailing speed match the black-carbon
audit, so the default values reproduce the reported baseline, scrubbed and
distillate results. The script writes a per-row table, a JSON report and a
code-driven figure.

Usage:
    python run_factor_sensitivity.py
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arctic_agent import (  # noqa: E402
    VesselParams,
    VoyageParams,
)
from arctic_agent.factor_sensitivity import (  # noqa: E402
    GRIDS,
    PARAMETERS,
    run_factor_sensitivity,
)

FIXED_SPEED = 12.705


def reference_parts():
    vessel = VesselParams(
        name="Reference Handymax",
        v_design=14.5,
        f_design=30.0,
        f_aux=1.2,
        dwt=60000.0,
        v_min=8.0,
        v_max=15.0,
        ice_speed_cap=None,
    )
    voyage = VoyageParams(
        distance_nm=8000.0,
        port_days=4.0,
        port_canal_fee=150000.0,
        freight_revenue=1200000.0,
    )
    return vessel, voyage


def make_figure(result) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    ax_a, ax_b, ax_c, ax_d = axes.flat
    axis_by_param = dict(zip(PARAMETERS, (ax_a, ax_b, ax_c)))
    titles = {
        "scrubber_removal": "(a) Scrubber removal fraction",
        "ef_main_residual": "(b) Residual main-engine factor",
        "ef_main_distillate": "(c) Distillate main-engine factor",
    }
    styles = {
        "baseline_hfo": ("#c0504d", "o"),
        "scrubbed_hfo": ("#1f6f8b", "s"),
        "vlsfo": ("#3f8f6b", "^"),
    }

    for parameter in PARAMETERS:
        ax = axis_by_param[parameter]
        parameter_rows = [
            row for row in result.one_axis_rows
            if row.parameter == parameter
        ]
        x_values = [row.value for row in parameter_rows]
        for scenario, (color, marker) in styles.items():
            y_values = [
                getattr(row, scenario) for row in parameter_rows
            ]
            ax.plot(x_values, y_values, color=color, marker=marker,
                    markersize=4, lw=1.3, label=scenario)
        ax.set_title(titles[parameter], fontsize=10)
        ax.set_xlabel("Parameter value")
        ax.set_ylabel("Black carbon (kg)")
        ax.grid(alpha=0.25, linewidth=0.5)

    # Panel d: reduction percentage ranges.
    comparisons = [item.comparison for item in result.reduction_ranges]
    index = range(len(comparisons))
    for i, item in enumerate(result.reduction_ranges):
        ax_d.errorbar(
            i, item.default_percent,
            yerr=[[item.default_percent - item.percent_low],
                  [item.percent_high - item.default_percent]],
            fmt="o", color="#7a5195", capsize=6, lw=1.3,
        )
    ax_d.set_xticks(list(index))
    ax_d.set_xticklabels(["Scrubbed HFO", "VLSFO"], fontsize=8)
    ax_d.set_ylabel("Reduction vs baseline (%)")
    ax_d.set_title("(d) Reduction percentage ranges", fontsize=10)
    ax_d.grid(alpha=0.25, linewidth=0.5)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    outputs = ROOT / "outputs"
    fig.savefig(outputs / "fig17_factor_sensitivity.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(outputs / "fig17_factor_sensitivity.pdf",
                bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    vessel, voyage = reference_parts()
    result = run_factor_sensitivity(vessel, voyage, FIXED_SPEED)

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    csv_path = outputs / "factor_sensitivity_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter", "value", "baseline_hfo",
                         "scrubbed_hfo", "vlsfo"])
        for row in result.one_axis_rows:
            writer.writerow([
                row.parameter, row.value, row.baseline_hfo,
                row.scrubbed_hfo, row.vlsfo,
            ])

    json_path = outputs / "factor_sensitivity.json"
    json_path.write_text(result.model_dump_json(indent=2),
                         encoding="utf-8")
    make_figure(result)
    print(json.dumps(result.model_dump(), indent=2)[:2200])
    print("Saved:", csv_path)
    print("Saved:", json_path)
    print("Saved:", outputs / "fig17_factor_sensitivity.png")


if __name__ == "__main__":
    main()
