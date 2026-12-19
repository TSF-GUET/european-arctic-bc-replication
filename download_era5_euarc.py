"""One-click ARCO download of ERA5 for the European Arctic study box.

The public Google Cloud ARCO-ERA5 archive is read anonymously, so no API key
is required. The spatial box covers all four HAIS study regions with one
continuous rectangle, and the output files use the ``euarc`` prefix so that
the original Northwest Passage files in ``data/era5`` are not overwritten.
Only the years already present in the HAIS extract are requested by default.

Run from this directory:
    python download_era5_euarc.py

Optional flags:
    --years 2013 2014 2015 2016 2020
    --workers 8
"""

from __future__ import annotations

import argparse
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from arctic_agent.data import (  # noqa: E402
    ARCOERA5Loader,
    DataConfig,
    NWPRegion,
)

# Years that already have a matching HAIS extract.
DEFAULT_YEARS = (2013, 2014, 2015, 2016, 2020)

# One continuous bounding box over the four regions, longitude 0..360 style.
# Longitude spans the Norwegian Sea box to North Cape, and latitude spans the
# Norwegian Sea up to the Longyear box (rounded up to 79.0).
EUROPEAN_ARCTIC_BOX = NWPRegion(
    lon_min=6.0,
    lon_max=25.5,
    lat_min=65.5,
    lat_max=79.0,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="*", type=int,
                        default=list(DEFAULT_YEARS))
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DataConfig()
    loader = ARCOERA5Loader(
        config,
        region=EUROPEAN_ARCTIC_BOX,
        name_prefix="euarc",
        max_workers=args.workers,
    )

    print("=" * 72)
    print("ARCO ERA5 download for the European Arctic box")
    print(f"  box: lon {EUROPEAN_ARCTIC_BOX.lon_min}-{EUROPEAN_ARCTIC_BOX.lon_max}, "
          f"lat {EUROPEAN_ARCTIC_BOX.lat_min}-{EUROPEAN_ARCTIC_BOX.lat_max}")
    print(f"  years: {args.years}")
    print("=" * 72)

    for position, year in enumerate(args.years, start=1):
        print(f"\nYear {year} ({position}/{len(args.years)})")
        wind_path, wave_path = loader.download_year(year)
        print(f"  wind: {wind_path.name}")
        print(f"  wave: {wave_path.name}")

    print("\n" + "-" * 72)
    print("Download complete. The European Arctic files use the 'euarc' prefix.")
    print("-" * 72)


if __name__ == "__main__":
    main()
