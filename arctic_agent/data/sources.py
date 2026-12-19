"""Registry of verified public data sources.

Each entry records the authoritative product identifier, the HTTPS base URL or
CDS dataset name, the file format, the temporal cadence and the authentication
mechanism. Product identifiers and DOIs are taken from the current NSIDC and
Copernicus documentation; if a provider reorganises its HTTPS tree, only the
base URL here needs to be corrected, and the exact location should always be
cross-checked against the data page's "HTTPS File System Location".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    base_url: str
    fmt: str
    cadence: str
    auth: str  # "earthdata" | "cds" | "none"
    doi: str | None = None


# NOAA/NSIDC passive-microwave sea ice concentration CDR, daily, 25 km grid.
# The NOAA HTTPS file system is publicly downloadable (no Earthdata account).
SEA_ICE_CONC = Source(
    key="g02202",
    title="NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration",
    base_url="https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily",
    fmt="netcdf",
    cadence="daily",
    auth="none",
    doi="10.7265/efmz-2t65",
)

# EASE-Grid sea ice age, weekly.
SEA_ICE_AGE = Source(
    key="nsidc0611",
    title="EASE-Grid Sea Ice Age, Version 4",
    base_url="https://daacdata.apps.nsidc.org/pub/DATASETS/nsidc0611_seaice_age_v4",
    fmt="netcdf",
    cadence="weekly",
    auth="earthdata",
    doi="10.5067/UTAV7490FEPB",
)

# ERA5 hourly single-level atmospheric and wave variables, 0.25 degree grid.
ERA5_SINGLE_LEVELS = Source(
    key="era5_sl",
    title="ERA5 hourly data on single levels from 1940 to present",
    base_url="reanalysis-era5-single-levels",
    fmt="netcdf",
    cadence="hourly",
    auth="cds",
)

SOURCES = {
    SEA_ICE_CONC.key: SEA_ICE_CONC,
    SEA_ICE_AGE.key: SEA_ICE_AGE,
    ERA5_SINGLE_LEVELS.key: ERA5_SINGLE_LEVELS,
}
