"""Verify the smoke-test ERA5 files (variables, dimensions, physical range).

Run after the smoke test so the downloaded 2019 wind and wave files can be
inspected before the full window is requested.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from arctic_agent.data import DataConfig, ERA5Loader  # noqa: E402


def inspect(target):
    from netCDF4 import Dataset
    import numpy as np

    if not target.exists():
        print(f"Not found: {target}. Run the smoke test first.\n")
        return

    print(f"File: {target}")
    print(f"Size on disk: {target.stat().st_size} bytes")
    with Dataset(target) as dataset:
        print("Dimensions:", {k: len(v) for k, v in dataset.dimensions.items()})
        print("Variables:", list(dataset.variables.keys()))
        for name, variable in dataset.variables.items():
            values = variable[:]
            if np.ma.isMaskedArray(values):
                values = values.filled(np.nan)
            if np.issubdtype(values.dtype, np.number):
                finite = values[np.isfinite(values)]
                if finite.size:
                    print(
                        f"  {name}: shape {values.shape}, "
                        f"range [{finite.min():.3f}, {finite.max():.3f}]"
                    )
    print()


def main():
    loader = ERA5Loader(DataConfig())
    inspect(loader.wind_path(2019))
    inspect(loader.wave_path(2019))


if __name__ == "__main__":
    main()
