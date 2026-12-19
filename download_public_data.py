"""One-click download of public environmental data (NSIDC ice + ERA5 wind/wave).

The script first runs a small smoke-test window so the local setup can be
verified cheaply; once that works, set SMOKE_TEST = False to retrieve the full
2013-2025 window. NSIDC sea-ice concentration is public and needs no account.

ERA5 has two backends.

* The default (USE_ARCO = True) reads the anonymous Google Cloud ARCO-ERA5
  Zarr archive, which needs no key and has no queue. Each Zarr chunk is a
  whole global grid for one time step, so the loader takes a fixed analysis
  hour per day (ARCO_SAMPLE_HOURS) through a discrete index rather than every
  hour. This keeps the queue-free transfer bounded for a daily-scale study;
  set ARCO_SAMPLE_HOURS = (0, 12) to match twice-daily CDS sampling.

* Set USE_ARCO = False to use the Copernicus CDS with the regional bounding
  box applied on the server, which transfers only the small NWP subset. That
  dataset currently allows one in-flight request and can be heavily queued,
  so jobs run strictly one at a time and transient failures are retried. It
  requires a configured CDS key.

Each stage reports progress and, where optional packages are missing, prints
the exact install command instead of failing opaquely.

Run:
    python download_public_data.py
"""

from __future__ import annotations

import pathlib
import sys
from datetime import date

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from arctic_agent.data import (  # noqa: E402
    ARCOERA5Loader,
    DataConfig,
    ERA5Loader,
    NSIDCLoader,
    assess_concentration,
)

# Keep the first run small; flip to False for the full study window.
SMOKE_TEST = True
SMOKE_START = date(2019, 1, 1)
SMOKE_END = date(2019, 1, 7)

# Default to the queue-free Google Cloud ARCO archive. False selects the
# Copernicus CDS (server-side regional subset, but subject to long queues).
USE_ARCO = True
# Fixed analysis hour(s) sampled per day from the ARCO archive.
ARCO_SAMPLE_HOURS = (12,)
# Parallel connections used to fetch the discrete daily chunks.
ARCO_MAX_WORKERS = 8
# The CDS ERA5 single-level dataset allows one in-flight request, so jobs run
# sequentially; transient failures are retried with these bounds.
CDS_MAX_ATTEMPTS = 5
CDS_WAIT_SECONDS = 30


def _have(package: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(package) is not None


def download_nsidc(config: DataConfig, start: date, end: date):
    print("[1/3] NSIDC sea-ice concentration (public, no account needed)")
    loader = NSIDCLoader(config)
    paths = loader.download_concentration_range(start, end)
    print(f"      Downloaded/cached {len(paths)} daily files under "
          f"{config.data_root}/nsidc/")

    if _have("netCDF4"):
        record = loader.read_concentration(paths[0])
        report = assess_concentration(record["raw"])
        for check in report.checks:
            print(f"      [{'PASS' if check.passed else 'FAIL'}] {check.name}: "
                  f"{check.detail}")
    else:
        print("      (Skip NetCDF quality read; install with 'pip install netCDF4'.)")
    return paths


def _download_era5_cds(config: DataConfig, start: date, end: date):
    print("[2/3] ERA5 wind/wave via CDS sequential requests "
          "(server-side regional subset)")
    if not config.cds_key:
        print("      CDSAPI_KEY not set; skipping ERA5. Configure the CDS key, "
              "then rerun.")
        return []
    if not _have("cdsapi"):
        print("      cdsapi not installed; run 'pip install \"cdsapi>=0.7.7\"'.")
        return []

    loader = ERA5Loader(config)
    years = [start.year] if SMOKE_TEST else None
    paths, failures = loader.download_sequential(
        years=years,
        max_attempts=CDS_MAX_ATTEMPTS,
        wait_seconds=CDS_WAIT_SECONDS,
    )
    if failures:
        print(f"      {len(failures)} request(s) failed; rerun to retry only "
              "the missing files (completed files are cached).")
    print(f"      {len(paths)} ERA5 file(s) available under "
          f"{config.data_root}/era5/")
    return paths


def _download_era5_arco(config: DataConfig, start: date, end: date):
    print("[2/3] ERA5 wind/wave via Google Cloud ARCO (anonymous, no queue, "
          f"daily sample at hours {list(ARCO_SAMPLE_HOURS)}, "
          f"{ARCO_MAX_WORKERS} parallel connections)")
    if not (_have("xarray") and _have("zarr")):
        print("      xarray/zarr not installed; run 'pip install xarray zarr'.")
        return []
    loader = ARCOERA5Loader(
        config, sample_hours=ARCO_SAMPLE_HOURS, max_workers=ARCO_MAX_WORKERS
    )
    if SMOKE_TEST:
        # Files are written per year; the smoke run writes the smoke year.
        paths = loader.download_year(start.year)
    else:
        paths = loader.download_study_window()
    print(f"      Wrote {len(paths)} ERA5 file(s) under "
          f"{config.data_root}/era5/")
    return paths


def download_era5(config: DataConfig, start: date, end: date):
    if USE_ARCO:
        return _download_era5_arco(config, start, end)
    return _download_era5_cds(config, start, end)


def main():
    config = DataConfig()
    if SMOKE_TEST:
        start, end = SMOKE_START, SMOKE_END
        print(f"SMOKE TEST window: {start} to {end}\n")
    else:
        start = date(config.start_year, 1, 1)
        end = date(config.end_year, 12, 31)
        print(f"FULL window: {start} to {end}\n")

    nsidc_paths = download_nsidc(config, start, end)
    era5_paths = download_era5(config, start, end)

    print("[3/3] Pipeline summary")
    print(f"      NSIDC files: {len(nsidc_paths)}")
    print(f"      ERA5 files : {len(era5_paths)}")
    if SMOKE_TEST:
        print("\nSmoke test complete. Set SMOKE_TEST = False and rerun for the "
              "full window.")


if __name__ == "__main__":
    main()
