"""NSIDC sea-ice concentration and ice-age loaders.

The loader builds the verified daily file names and HTTPS URLs, downloads the
requested range through the cached :class:`Downloader`, and exposes a thin
NetCDF reader. The live layout (verified against the NSIDC HTTPS tree) is::

    G02202_V6/north/daily/<year>/sic_psn25_<YYYYMMDD>_<satellite>_v06r00.nc

The file name embeds a source-satellite token that changes over time (F17 for
2013-2024, am2 from 2025), so a year-to-satellite map is maintained and a
directory-discovery fallback is provided for any unmapped year. The NOAA HTTPS
file system is public, hence no Earthdata account is required for this product.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path

import httpx

from .config import DataConfig
from .download import Downloader
from .sources import SEA_ICE_AGE, SEA_ICE_CONC

CONC_FILE_TEMPLATE = "sic_psn25_{ymd}_{sat}_v06r00.nc"
CONC_REVISION = "v06r00"
CONC_VARIABLE = "cdr_seaice_conc"
# Concentration flag values outside the physical 0..1 fraction (per user guide).
CONC_MISSING = 255
CONC_LAND = 254

# Verified source-satellite token embedded in each daily file name.
SATELLITE_BY_YEAR = {year: "F17" for year in range(2013, 2025)}
SATELLITE_BY_YEAR[2025] = "am2"
SATELLITE_BY_YEAR[2026] = "am2"


def satellite_for_year(year: int) -> str:
    return SATELLITE_BY_YEAR.get(year, "F17")


def daterange(start: date, end: date):
    """Yield every calendar date from start through end inclusive."""
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def concentration_filename(day: date, satellite: str | None = None) -> str:
    sat = satellite or satellite_for_year(day.year)
    return CONC_FILE_TEMPLATE.format(ymd=day.strftime("%Y%m%d"), sat=sat)


def list_remote_filenames(
    year: int, client: httpx.Client | None = None
) -> dict[str, str]:
    """List a year's directory and map each YYYYMMDD to its real file name."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=30.0)
    try:
        response = client.get(f"{SEA_ICE_CONC.base_url}/{year}/")
        response.raise_for_status()
        mapping: dict[str, str] = {}
        for filename in re.findall(r'href="([^"]+\.nc)"', response.text):
            match = re.search(r"_(\d{8})_", filename)
            if match:
                mapping[match.group(1)] = filename
        return mapping
    finally:
        if own:
            client.close()


class NSIDCLoader:
    def __init__(
        self,
        config: DataConfig,
        downloader: Downloader | None = None,
    ):
        self._config = config
        self._downloader = downloader or Downloader(config)
        self._conc_dir = config.subdir("nsidc/concentration")
        self._age_dir = config.subdir("nsidc/ice_age")
        self._index_cache: dict[int, dict[str, str]] = {}

    def concentration_url(self, day: date) -> str:
        filename = concentration_filename(day)
        return f"{SEA_ICE_CONC.base_url}/{day.year}/{filename}"

    def concentration_path(self, day: date) -> Path:
        return self._conc_dir / concentration_filename(day)

    def discover_filename(
        self, day: date, client: httpx.Client | None = None
    ) -> str | None:
        """Return the real remote file name via directory listing (fallback)."""
        if day.year not in self._index_cache:
            self._index_cache[day.year] = list_remote_filenames(day.year, client)
        return self._index_cache[day.year].get(day.strftime("%Y%m%d"))

    def download_concentration_range(
        self, start: date, end: date, force: bool = False
    ) -> list[Path]:
        paths = []
        for day in daterange(start, end):
            paths.append(
                self._downloader.download(
                    self.concentration_url(day),
                    self.concentration_path(day),
                    force=force,
                )
            )
        return paths

    def download_study_window(self, force: bool = False) -> list[Path]:
        return self.download_concentration_range(
            date(self._config.start_year, 1, 1),
            date(self._config.end_year, 12, 31),
            force=force,
        )

    def read_concentration(self, path: Path) -> dict:
        try:
            from netCDF4 import Dataset
        except ImportError as exc:
            raise RuntimeError(
                "Reading NetCDF requires the optional 'netCDF4' package "
                "(pip install netCDF4). Downloading does not require it."
            ) from exc

        with Dataset(path, "r") as dataset:
            # netCDF4 applies the 0.01 scale factor, so values are 0..1 fractions.
            values = dataset.variables[CONC_VARIABLE][:].filled(CONC_MISSING)
            return {
                "path": str(path),
                "variable": CONC_VARIABLE,
                "shape": list(values.shape),
                "raw": values,
                "source": SEA_ICE_CONC.key,
            }
