"""One-click semi-realistic validation-gate benchmark.

The script anchors a price-shock scenario to the real control cells, builds the
semi-realistic observed panel, and evaluates a correctly specified and a
misspecified independent simulation through the frozen gate. It writes a
machine-readable audit and a code-driven figure. The study is offline and
deterministic.

Usage:
    python run_semi_real_gate.py
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from arctic_agent.schemas import VesselParams, VoyageParams  # noqa: E402
from arctic_agent.semi_real_gate import (  # noqa: E402
    SemiRealConfig,
    build_semi_real_panel,
    run_semi_real_gate,
)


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
    return vessel, voyage


def make_figure(study, panel, outputs: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    # Panel A: observed group means across the two periods.
    frame = panel.frame
    summary = frame.groupby(["treated", "post"])["y"].mean().unstack()
    x = [0, 1]
    width = 0.35
    treated_means = [summary.loc[True, False], summary.loc[True, True]]
    control_means = [summary.loc[False, False], summary.loc[False, True]]
    axes[0].bar([i - width / 2 for i in x], treated_means, width,
                label="Treated", color="#1f6f8b")
    axes[0].bar([i + width / 2 for i in x], control_means, width,
                label="Control", color="#c0843d")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Pre shock", "Post shock"])
    axes[0].set_ylabel("Observed speed (knots)")
    axes[0].set_title("Semi-realistic observed panel")
    axes[0].legend(frameon=False)

    # Panel B: standardized discrepancy for the two simulations.
    labels = ["Correctly specified", "Misspecified"]
    values = [
        study.correct_gate.standardized_discrepancy,
        study.misspecified_gate.standardized_discrepancy,
    ]
    colors = ["#4f8a52", "#c0504d"]
    axes[1].bar(labels, values, color=colors)
    axes[1].axhline(study.correct_gate.tolerance, color="gray",
                    linestyle="--", linewidth=1, label="Frozen tolerance")
    for i, value in enumerate(values):
        axes[1].text(i, value + 0.08, f"{value:.2f}", ha="center")
    axes[1].set_ylabel("Standardized discrepancy (SE)")
    axes[1].set_title("Gate discrepancy by simulation")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(outputs / "fig14_semi_real_gate.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(outputs / "fig14_semi_real_gate.pdf",
                bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    real_panel = pd.read_parquet(
        ROOT / "outputs" / "euarc_did_panel.parquet"
    )
    real_control = real_panel[~real_panel["treated"]].copy()
    vessel, voyage = build_context()
    config = SemiRealConfig()

    study = run_semi_real_gate(real_control, vessel, voyage, config)
    panel, _ = build_semi_real_panel(
        real_control, vessel, voyage, config
    )

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    make_figure(study, panel, outputs)

    json_path = outputs / "semi_real_gate.json"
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

    print("True effect:", study.true_effect)
    print("Observed ATT:", study.observed_att, "SE:", study.observed_se)
    print("Correct gate passed:", study.correct_gate.passed,
          "discrepancy:",
          round(study.correct_gate.standardized_discrepancy, 3))
    print("Misspecified gate passed:",
          study.misspecified_gate.passed, "discrepancy:",
          round(study.misspecified_gate.standardized_discrepancy, 3))
    print("Saved:", json_path.name, "fig14_semi_real_gate.png/.pdf")


if __name__ == "__main__":
    main()
