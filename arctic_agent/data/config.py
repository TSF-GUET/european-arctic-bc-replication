"""Configuration for real-data ingestion.

Local storage paths and all credentials are read from environment variables so
that no secrets are hard-coded. NSIDC requires a free Earthdata Login account,
while ERA5 uses the new Copernicus CDS API key. The Northwest Passage (NWP)
bounding box and the study window are defined here and reused by every loader.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _project_root() -> Path:
    # .../arctic_agent/arctic_agent/data/config.py -> project root is three up.
    return Path(__file__).resolve().parents[2]


@dataclass
class NWPRegion:
    """Approximate Northwest Passage bounding box, degrees (lon east-positive)."""

    lon_min: float = -130.0
    lon_max: float = -60.0
    lat_min: float = 65.0
    lat_max: float = 80.0

    def as_bbox(self) -> dict:
        return {
            "lon_min": self.lon_min,
            "lon_max": self.lon_max,
            "lat_min": self.lat_min,
            "lat_max": self.lat_max,
        }


@dataclass
class DataConfig:
    """Paths, credentials and spatial/temporal scope for data ingestion."""

    data_root: Path = field(
        default_factory=lambda: Path(
            os.getenv("ARCTIC_DATA_ROOT", str(_project_root() / "data"))
        )
    )
    earthdata_username: str = field(
        default_factory=lambda: os.getenv("EARTHDATA_USERNAME", "")
    )
    earthdata_password: str = field(
        default_factory=lambda: os.getenv("EARTHDATA_PASSWORD", "")
    )
    cds_url: str = field(
        default_factory=lambda: os.getenv(
            "CDSAPI_URL", "https://cds.climate.copernicus.eu/api"
        )
    )
    cds_key: str = field(default_factory=lambda: os.getenv("CDSAPI_KEY", ""))
    start_year: int = 2013
    end_year: int = 2025
    region: NWPRegion = field(default_factory=NWPRegion)

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root)

    def subdir(self, name: str) -> Path:
        path = self.data_root / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def has_earthdata(self) -> bool:
        return bool(self.earthdata_username and self.earthdata_password)
