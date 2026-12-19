"""Build the HAIS request package: WKT polygons, GeoJSON, a map and an order plan.

Run this once to prepare every static artefact needed to order the free
Kystverket Historical AIS data. The HAIS web form accepts up to five WKT
polygons in EPSG:4326 but only delivers one calendar year per order, so the
script also prints the year-by-year list of orders required to cover the full
study window. Nothing here contacts the network or a language model.

Outputs are written under ``<data root>/hais_request/``:
  * ``hais_regions.wkt.txt``  - one WKT polygon per line, ready to paste;
  * ``hais_regions.geojson``  - the same regions as a GeoJSON collection;
  * ``hais_regions_map.png``  - a labelled map of treated and control areas.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from arctic_agent.data.config import DataConfig
from arctic_agent.data.regions import (
    HAIS_REGIONS,
    geojson_feature_collection,
)

ROLE_COLOURS = {"treated": "#c0392b", "control": "#2471a3"}


def _output_dir(config: DataConfig) -> Path:
    path = config.data_root / "hais_request"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_wkt(config: DataConfig) -> Path:
    """Write one paste-ready WKT polygon per line."""
    path = _output_dir(config) / "hais_regions.wkt.txt"
    lines = [
        f"# {region.name} ({region.role}) - paste into one HAIS area box"
        for region in HAIS_REGIONS
    ]
    lines.extend(region.as_wkt() for region in HAIS_REGIONS)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_geojson(config: DataConfig) -> Path:
    """Write the GeoJSON FeatureCollection for local tooling and records."""
    path = _output_dir(config) / "hais_regions.geojson"
    path.write_text(
        json.dumps(geojson_feature_collection(), indent=2), encoding="utf-8"
    )
    return path


def write_map(config: DataConfig) -> Path:
    """Render a labelled map of the treated and control regions."""
    fig, ax = plt.subplots(figsize=(8.5, 7.0))

    for region in HAIS_REGIONS:
        colour = ROLE_COLOURS[region.role]
        x0, y0 = region.lon_min, region.lat_min
        width = region.lon_max - region.lon_min
        height = region.lat_max - region.lat_min
        ax.add_patch(
            plt.Rectangle(
                (x0, y0),
                width,
                height,
                fill=True,
                facecolor=colour,
                alpha=0.18,
                edgecolor=colour,
                linewidth=2.0,
            )
        )
        ax.text(
            x0 + width / 2,
            y0 + height / 2,
            f"{region.name}\n({region.role})",
            ha="center",
            va="center",
            fontsize=10,
            color=colour,
            weight="bold",
        )

    ax.set_xlim(4, 28)
    ax.set_ylim(64.5, 80)
    ax.set_xlabel("Longitude (degrees east)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title(
        "HAIS study regions: two Arctic treated areas and two Norwegian Sea controls"
    )
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_xticks(range(6, 28, 3))
    ax.set_yticks(range(65, 80, 2))
    ax.legend(
        handles=[
            Patch(facecolor=ROLE_COLOURS["treated"], alpha=0.3, label="Treated (Arctic HFO ban)"),
            Patch(facecolor=ROLE_COLOURS["control"], alpha=0.3, label="Control (Norwegian Sea)"),
        ],
        loc="lower right",
    )
    fig.tight_layout()
    path = _output_dir(config) / "hais_regions_map.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def print_order_plan(config: DataConfig) -> None:
    """Print the per-year orders and the fixed request settings."""
    print("=" * 70)
    print("HAIS ORDER PLAN")
    print("=" * 70)
    print("Portal: https://hais.kystverket.no/")
    print("One order covers at most one calendar year. Place one order per year.")
    print("Paste all four polygons into the area boxes of every order.\n")
    for year in range(config.start_year, config.end_year + 1):
        print(f"  {year}: from {year}-01-01  to  {year}-12-31")
    n_years = config.end_year - config.start_year + 1
    print(
        f"\nTotal orders: {n_years} (each returns a zip with a position/ folder)."
    )

    print("\nFixed settings for every order:")
    print("  Format : Parquet (recommended; includes GEOMETRY in EPSG:4326)")
    print("  Areas  : the three WKT polygons from hais_regions.wkt.txt")
    print("  Filter : leave ship type untouched so all vessel types are kept")
    print("  Licence: NLOD, cite Kystverket as the source in published work")
    print("  Note   : fishing vessels <15 m and leisure vessels <45 m are absent")


def main() -> None:
    config = DataConfig()
    wkt_path = write_wkt(config)
    geojson_path = write_geojson(config)
    map_path = write_map(config)

    print("WKT polygons (paste-ready):")
    for region in HAIS_REGIONS:
        print(f"  [{region.name}] {region.as_wkt()}")

    print_order_plan(config)

    print("\n" + "=" * 70)
    print("FILES WRITTEN")
    print("=" * 70)
    for path in (wkt_path, geojson_path, map_path):
        print(f"  {path}")


if __name__ == "__main__":
    main()
