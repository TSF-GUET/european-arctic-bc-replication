"""Offline demonstration of the real-data ingestion pipeline.

The demo never touches the network: it shows the verified source registry, the
daily file/URL construction for NSIDC, the CDS request construction for ERA5,
the quality checks on a synthetic array and the daily alignment of mismatched
series. It also prints the exact environment variables required for a real
download, so the same code can be pointed at live data by adding credentials.

Run:
    python data_demo.py
"""

from __future__ import annotations

import pathlib
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from arctic_agent.data import (  # noqa: E402
    DataConfig,
    NSIDCLoader,
    SOURCES,
    WAVE_VARIABLES,
    WIND_VARIABLES,
    align_to_daily_index,
    assess_concentration,
    build_era5_request,
    concentration_filename,
)


def main():
    config = DataConfig()

    print("=" * 70)
    print("1. VERIFIED PUBLIC SOURCES")
    print("=" * 70)
    for key, source in SOURCES.items():
        print(f"  {key:10s} {source.cadence:6s} {source.fmt:7s} "
              f"auth={source.auth:9s} doi={source.doi or '-'}")

    print("\n" + "=" * 70)
    print("2. NSIDC DAILY FILE / URL (no network call)")
    print("=" * 70)
    loader = NSIDCLoader(config)
    day = date(2019, 3, 15)
    print("  file:", concentration_filename(day))
    print("  url :", loader.concentration_url(day))

    print("\n" + "=" * 70)
    print("3. ERA5 CDS REQUEST FOR THE NWP BOX")
    print("=" * 70)
    wind_request = build_era5_request(2019, config, WIND_VARIABLES)
    wave_request = build_era5_request(2019, config, WAVE_VARIABLES)
    print("  wind variables:", wind_request["variable"])
    print("  wave variables:", wave_request["variable"])
    print("  area N,W,S,E:", wind_request["area"])
    print("  sample times:", wind_request["time"])

    print("\n" + "=" * 70)
    print("4. QUALITY CHECK ON A SYNTHETIC GRID")
    print("=" * 70)
    grid = np.array([[0.1, 0.8, 255], [0.4, 0.6, 254]])
    report = assess_concentration(grid)
    for check in report.checks:
        print(f"  [{'PASS' if check.passed else 'FAIL'}] {check.name}: {check.detail}")

    print("\n" + "=" * 70)
    print("5. ALIGNMENT OF MISMATCHED SERIES TO A DAILY INDEX")
    print("=" * 70)
    ice = pd.Series(
        [0.4, 0.5], index=pd.to_datetime(["2019-01-01", "2019-01-02"])
    )
    aligned = align_to_daily_index(
        {"ice_conc": ice}, date(2019, 1, 1), date(2019, 1, 3)
    )
    print(aligned.to_string(index=False))

    print("\n" + "=" * 70)
    print("FOR A REAL DOWNLOAD, SET THESE ENVIRONMENT VARIABLES")
    print("=" * 70)
    print("  NSIDC: EARTHDATA_USERNAME, EARTHDATA_PASSWORD (free Earthdata Login)")
    print("  ERA5 : CDSAPI_KEY (new Copernicus CDS), plus optional cdsapi package")
    print("  Local data root: ARCTIC_DATA_ROOT (default: project/data)")
    print("  After downloading, run 'python align_environment.py' to align the grids.")


if __name__ == "__main__":
    main()
