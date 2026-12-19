"""One-click empirical fleet-composition decomposition on the real HAIS zips.

The pre-event and post-event yearly zips are streamed without extraction, and
every clean report is accumulated per grid cell, calendar month and MMSI. The
role mean speed change is decomposed into within, composition and interaction
terms under the same cell-month equal weighting used in the empirical model,
and the terms are differenced across roles to form a difference-in-differences
decomposition. Outputs are written under ``outputs/`` together with a code
driven figure.

Run from this directory:
    python run_composition.py

Optional flags:
    --source DIR      folder that holds the YYYY.zip files
    --pre 2019        pre-event year (default 2019)
    --post 2020       post-event year (default 2020)
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from arctic_agent.composition import (  # noqa: E402
    decompose_role,
    stream_cell_mmsi_stats,
)
from arctic_agent.data import ProgressReporter  # noqa: E402
from arctic_agent.data.regions import region_grid_frame  # noqa: E402

DEFAULT_SOURCE = r"C:\Users\Administrator\Downloads\Compressed"
OBSERVED_DELTA = 0.6556328028120169


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--pre", type=int, default=2019)
    parser.add_argument("--post", type=int, default=2020)
    return parser.parse_args()


def _progress(label: str, total: int) -> ProgressReporter:
    return ProgressReporter(total, label=label)


def _vessel_speeds(stats: pd.DataFrame, role: str) -> pd.DataFrame:
    """Aggregate cell-month rows to one message-weighted speed per MMSI."""
    sub = stats.loc[
        (stats["role"] == role) & (stats["speed_count"] > 0)
    ]
    grouped = sub.groupby("mmsi").agg(
        speed_sum=("speed_sum", "sum"),
        speed_count=("speed_count", "sum"),
    )
    grouped["speed"] = grouped["speed_sum"] / grouped["speed_count"]
    return grouped.reset_index()


def _make_figure(roles, pre_stats, post_stats, output_stem: pathlib.Path) -> None:
    by_role = {d.role: d for d in roles}
    role_names = [d.role for d in roles]
    colors = {"within": "#4C72B0", "composition": "#DD8452", "interaction": "#55A868"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel 1: role mean speed before and after.
    ax = axes[0, 0]
    x = np.arange(len(role_names))
    width = 0.35
    pre_means = [by_role[r].pre_mean for r in role_names]
    post_means = [by_role[r].post_mean for r in role_names]
    ax.bar(x - width / 2, pre_means, width, label="pre", color="#9ec1e0")
    ax.bar(x + width / 2, post_means, width, label="post", color="#4C72B0")
    for i, role in enumerate(role_names):
        d = by_role[role]
        ax.annotate(
            f"{d.change:+.2f}",
            (i, max(d.pre_mean, d.post_mean) + 0.25),
            ha="center", fontsize=9, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(role_names)
    ax.set_ylabel("Mean speed (knots)")
    ax.set_title("(a) Role mean speed")
    ax.legend(frameon=False)

    # Panel 2: DiD components as a stacked horizontal bar.
    ax = axes[0, 1]
    treated = by_role["treated"]
    control = by_role["control"]
    components = [
        ("within", treated.within - control.within),
        ("composition", treated.composition - control.composition),
        ("interaction", treated.interaction - control.interaction),
    ]
    left = 0.0
    for label, value in components:
        ax.barh([0], [value], left=left, color=colors[label], label=label)
        ax.text(
            left + value / 2, -0.42, f"{value:+.3f}",
            ha="center", va="top", fontsize=8,
        )
        left += value
    did = sum(value for _, value in components)
    ax.axvline(OBSERVED_DELTA, color="black", linestyle="--", linewidth=1.2)
    ax.text(
        OBSERVED_DELTA, 0.48, f"observed {OBSERVED_DELTA:+.3f}",
        ha="center", fontsize=8.5,
    )
    ax.set_yticks([0])
    ax.set_yticklabels(["model DiD"])
    ax.set_ylim(-0.75, 0.7)
    ax.set_title(f"(b) DiD decomposition (model total {did:+.3f})")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)

    # Panel 3: persistent, entering and leaving vessel counts.
    ax = axes[1, 0]
    x = np.arange(len(role_names))
    stayers = [by_role[r].n_stayers for r in role_names]
    entrants = [by_role[r].n_entrants for r in role_names]
    exiters = [by_role[r].n_exiters for r in role_names]
    ax.bar(x - width, stayers, width, label="stayers", color="#4C72B0")
    ax.bar(x, entrants, width, label="entrants", color="#DD8452")
    ax.bar(x + width, exiters, width, label="exiters", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(role_names)
    ax.set_ylabel("Number of vessels (MMSI)")
    ax.set_title("(c) Vessel turnover")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel 4: treated-role vessel speed distribution before and after.
    ax = axes[1, 1]
    pre_vessels = _vessel_speeds(pre_stats, "treated")
    post_vessels = _vessel_speeds(post_stats, "treated")
    bins = np.linspace(0, 16, 33)
    ax.hist(
        pre_vessels["speed"], bins=bins,
        weights=pre_vessels["speed_count"], density=True,
        alpha=0.55, color="#9ec1e0", label="pre",
    )
    ax.hist(
        post_vessels["speed"], bins=bins,
        weights=post_vessels["speed_count"], density=True,
        alpha=0.55, color="#4C72B0", label="post",
    )
    ax.set_xlabel("Vessel mean speed (knots)")
    ax.set_ylabel("Report-weighted density")
    ax.set_title("(d) Treated speed distribution")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".png"), dpi=300)
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    source_dir = pathlib.Path(args.source)
    pre_zip = source_dir / f"{args.pre}.zip"
    post_zip = source_dir / f"{args.post}.zip"
    for zip_path in (pre_zip, post_zip):
        if not zip_path.exists():
            raise FileNotFoundError(f"HAIS year zip not found: {zip_path}")

    print("=" * 72)
    print("Empirical fleet-composition decomposition")
    print("=" * 72)
    print(f"Pre window : {pre_zip.name}")
    print(f"Post window: {post_zip.name}")

    grid = region_grid_frame()
    print(f"Grid nodes={len(grid)}, unique cells={grid['unit_id'].nunique()}")

    print("\nStreaming pre-event window...")
    pre_stats = stream_cell_mmsi_stats(
        [str(pre_zip)], grid, progress=_progress
    )
    print("\nStreaming post-event window...")
    post_stats = stream_cell_mmsi_stats(
        [str(post_zip)], grid, progress=_progress
    )

    roles = tuple(
        decompose_role(role, pre_stats, post_stats)
        for role in sorted(set(pre_stats["role"]).union(post_stats["role"]))
    )

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    pre_stats.to_parquet(
        output_dir / "composition_pre_cellmmsi.parquet", index=False
    )
    post_stats.to_parquet(
        output_dir / "composition_post_cellmmsi.parquet", index=False
    )

    role_rows = [dataclasses.asdict(d) for d in roles]
    csv_path = output_dir / "composition_decomposition.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(role_rows[0].keys()))
        writer.writeheader()
        writer.writerows(role_rows)

    treated = next(d for d in roles if d.role == "treated")
    control = next(d for d in roles if d.role == "control")
    summary = {
        "pre_year": args.pre,
        "post_year": args.post,
        "observed_delta": OBSERVED_DELTA,
        "did": treated.change - control.change,
        "did_within": treated.within - control.within,
        "did_composition": treated.composition - control.composition,
        "did_interaction": treated.interaction - control.interaction,
        "roles": role_rows,
    }
    json_path = output_dir / "composition_result.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure_stem = output_dir / "fig8_composition"
    _make_figure(roles, pre_stats, post_stats, figure_stem)

    print("\n" + "-" * 72)
    for d in roles:
        print(
            f"{d.role:8s} pre={d.pre_mean:6.3f} post={d.post_mean:6.3f} "
            f"change={d.change:+.3f} | within={d.within:+.3f} "
            f"composition={d.composition:+.3f} interaction={d.interaction:+.3f}"
        )
        print(
            f"         stayers={d.n_stayers} entrants={d.n_entrants} "
            f"exiters={d.n_exiters}"
        )
    print("-" * 72)
    print(f"DiD model      : {summary['did']:+.4f}")
    print(f"  within       : {summary['did_within']:+.4f}")
    print(f"  composition  : {summary['did_composition']:+.4f}")
    print(f"  interaction  : {summary['did_interaction']:+.4f}")
    print(f"Observed delta : {OBSERVED_DELTA:+.4f}")
    print(f"\nWritten: {csv_path.name}, {json_path.name}, fig8_composition.png/pdf")


if __name__ == "__main__":
    main()
