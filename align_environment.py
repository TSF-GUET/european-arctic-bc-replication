"""One-click alignment of downloaded ERA5 and NSIDC data onto one grid.

This script reads the annual ERA5 wind/wave files and the daily NSIDC
sea-ice concentration files written by ``download_public_data.py``. It remaps
the sea-ice concentration onto the regular ERA5 lat/lon grid by nearest
neighbour and normalises both sources to one calendar-day index. It then writes
two outputs under the data root:

* a full gridded NetCDF (u10, v10, swh, sic) for spatial analysis, and
* a regional daily CSV (spatial means) ready to join the DiD panel.

No network access is needed and no paths are hard-coded. The data root follows
the ``ARCTIC_DATA_ROOT`` environment variable and otherwise defaults to
``project/data``.

Run:
    python align_environment.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from arctic_agent.data import (  # noqa: E402
    DataConfig,
    ProgressReporter,
    build_aligned_environment,
    regional_daily_summary,
)


def _progress(label: str, total: int):
    """Reporter factory used by the loaders; None disables progress."""
    return ProgressReporter(total, label=label)


def _have(package: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(package) is not None


def _count(directory: pathlib.Path, pattern: str) -> int:
    return sum(1 for _ in directory.glob(pattern)) if directory.exists() else 0


def main() -> None:
    config = DataConfig()
    era5_dir = config.data_root / "era5"
    nsidc_dir = config.data_root / "nsidc"
    out_csv = config.data_root / "aligned_environment.csv"
    out_nc = config.data_root / "aligned_environment.nc"

    print("=" * 70)
    print("ALIGN ERA5 WIND/WAVE WITH NSIDC SEA ICE (offline)")
    print("=" * 70)
    print(f"  data root : {config.data_root}")
    print(f"  ERA5 dir  : {era5_dir}")
    print(f"  NSIDC dir : {nsidc_dir}")

    n_era5 = _count(era5_dir, "era5_nwp_*.nc")
    n_nsidc = _count(nsidc_dir, "**/sic_psn25_*.nc")
    print(f"  ERA5 files found : {n_era5}")
    print(f"  NSIDC files found: {n_nsidc}")

    if n_era5 == 0 or n_nsidc == 0:
        missing = []
        if n_era5 == 0:
            missing.append("ERA5")
        if n_nsidc == 0:
            missing.append("NSIDC")
        print(
            "\n  No " + " / ".join(missing) + " files found. Run "
            "'python download_public_data.py' with SMOKE_TEST = False first."
        )
        return

    for package, hint in (
        ("xarray", "pip install xarray"),
        ("pyproj", "pip install pyproj"),
        ("netCDF4", "pip install netCDF4"),
    ):
        if not _have(package):
            print(f"\n  {package} not installed; run '{hint}'.")
            return

    print("\n[1/3] Building aligned environment (nearest-neighbour ice remap)...")
    aligned = build_aligned_environment(
        era5_dir=era5_dir,
        nsidc_dir=nsidc_dir,
        progress=_progress,
    )
    print(aligned)

    print("\n[2/3] Writing regional daily summary CSV...")
    summary = regional_daily_summary(aligned)
    summary.to_csv(out_csv, index=False)
    print(f"  wrote {len(summary)} rows -> {out_csv}")

    print("\n[3/3] Writing full gridded NetCDF (compressed)...")
    encoding = {
        name: {"zlib": True, "complevel": 4} for name in aligned.data_vars
    }
    encoding["time"] = {
        "units": "hours since 1900-01-01 00:00:00",
        "calendar": "gregorian",
    }
    print("  writing full grid, this may take a while...", flush=True)
    aligned.to_netcdf(out_nc, encoding=encoding)
    print(f"  wrote -> {out_nc}")

    print("\nDone. The CSV can be joined directly to the DiD panel.")


if __name__ == "__main__":
    main()
