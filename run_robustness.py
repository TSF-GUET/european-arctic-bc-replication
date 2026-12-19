"""One-click alternative-control and placebo study.

The script loads the real DiD panel, recomputes the cell-month equal-weighted
estimate under alternative control and treated sets, and then runs false-policy
placebo tests inside the pre-event window. It writes a machine-readable output,
a comparison table and a code-driven figure. The whole study is offline and
deterministic.

Usage:
    python run_robustness.py
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from datetime import date, datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from arctic_agent.robustness import run_robustness_study  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "euarc_did_panel.parquet"
PLACEBO_DATES = [
    date(2015, 1, 1),
    date(2016, 1, 1),
    date(2017, 1, 1),
    date(2018, 1, 1),
]


def make_figure(study, outputs: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    # Panel A: ATT under alternative unit specifications.
    spec_names = [s.specification for s in study.control_specs]
    atts = [s.att for s in study.control_specs]
    y_index = range(len(spec_names))
    colors = ["#1f6f8b" if att > 0 else "#c0504d" for att in atts]
    axes[0].barh(list(y_index), atts, color=colors)
    axes[0].axvline(study.headline_att, color="gray", linestyle="--",
                    linewidth=1, label="Headline estimate")
    for i, att in enumerate(atts):
        axes[0].text(att + (0.03 if att >= 0 else -0.03), i, f"{att:.2f}",
                     va="center",
                     ha="left" if att >= 0 else "right", fontsize=9)
    axes[0].set_yticks(list(y_index))
    axes[0].set_yticklabels(spec_names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Difference-in-differences ATT (knots)")
    axes[0].set_title("ATT under alternative controls")
    axes[0].legend(frameon=False, loc="lower right")

    # Panel B: placebo timing estimates.
    labels = [p.placebo_date[:7] for p in study.placebos]
    values = [p.att for p in study.placebos]
    x = range(len(labels))
    axes[1].bar(list(x), values, color="#6a8caf")
    axes[1].axhline(study.headline_att, color="#c0504d", linestyle="--",
                    linewidth=1, label="Headline estimate")
    for i, value in enumerate(values):
        axes[1].text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Placebo ATT (knots)")
    axes[1].set_xlabel("False policy date")
    axes[1].set_title("Placebo timings inside the pre window")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(outputs / "fig12_robustness.png", dpi=300, bbox_inches="tight")
    fig.savefig(outputs / "fig12_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH)
    study = run_robustness_study(panel, PLACEBO_DATES)

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    table_path = outputs / "robustness_control_specs.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "specification", "att", "n_treated_units", "n_control_units",
            "treated_pre", "treated_post", "control_pre", "control_post",
        ])
        for spec in study.control_specs:
            m = spec.cell_means
            writer.writerow([
                spec.specification, spec.att, spec.n_treated_units,
                spec.n_control_units, round(m.treated_pre, 3),
                round(m.treated_post, 3), round(m.control_pre, 3),
                round(m.control_post, 3),
            ])

    placebo_path = outputs / "robustness_placebos.csv"
    with placebo_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["placebo_date", "att", "pre_periods", "post_periods"])
        for placebo in study.placebos:
            writer.writerow([
                placebo.placebo_date, placebo.att,
                placebo.n_placebo_pre_periods,
                placebo.n_placebo_post_periods,
            ])

    json_path = outputs / "robustness_study.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "study": json.loads(study.model_dump_json()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    make_figure(study, outputs)

    print("Headline ATT:", study.headline_att)
    print("ATT range across specs:", study.att_range_across_specs)
    for spec in study.control_specs:
        print(f"  {spec.specification:32s} att={spec.att: .3f}")
    print("Placebo estimates:")
    for placebo in study.placebos:
        print(f"  {placebo.placebo_date} att={placebo.att: .3f}")
    print("Saved:", table_path.name, placebo_path.name,
          json_path.name, "fig12_robustness.png/.pdf")


if __name__ == "__main__":
    main()
