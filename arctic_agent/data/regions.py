"""Study regions for the free HAIS route in the European Arctic.

When the PAME ASTD extract is unavailable, the empirical design moves from the
Northwest Passage to the European Arctic, which is fully covered by the free
Kystverket Historical AIS (HAIS) service. Each region is an axis-aligned
rectangle whose edges sit on the 0.25-degree ERA5 grid, so an AIS point
clipped to a region snaps to the same environmental cells used by the DiD
panel.

The HAIS form imposes two hard limits that shape these definitions: at most
five regions per order and a combined area of no more than 50,000 square
kilometres. Large rectangles are rejected as "Område for stort", and a region
crossing land or the coverage boundary is clipped to the valid marine area.
The four regions therefore stay compact, centre on distinct shipping nodes
and avoid the broken Norwegian coast, and their combined area is held below
the limit with a safety margin.

Two treated regions lie inside the Arctic area covered by the 2024 HFO ban,
and two control regions lie on the open Norwegian Sea, south of the ban but
inside the Norwegian economic zone. The control regions absorb common shocks
for the regional 2024 event while remaining exposed to the global 2020
sulphur cap, which is the contrast the two-event design requires.

HAIS accepts WKT polygons in EPSG:4326 with longitude listed before latitude.
The helpers emit that exact WKT and an equivalent GeoJSON geometry, so the
same definition drives both the manual request and the local loaders.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
# HAIS rejects an order whose combined regions exceed this total area.
MAX_TOTAL_AREA_KM2 = 50_000.0
# HAIS accepts at most this many regions in a single order.
MAX_REGION_COUNT = 5


@dataclass(frozen=True)
class StudyRegion:
    """One rectangular study area, degrees east and north (EPSG:4326)."""

    name: str
    role: str
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float

    def __post_init__(self) -> None:
        if self.lon_min >= self.lon_max or self.lat_min >= self.lat_max:
            raise ValueError(
                f"Region {self.name}: minimum bounds must be below maximum."
            )
        if not -180.0 <= self.lon_min < self.lon_max <= 180.0:
            raise ValueError(f"Region {self.name}: longitude out of range.")
        if not -90.0 <= self.lat_min < self.lat_max <= 90.0:
            raise ValueError(f"Region {self.name}: latitude out of range.")

    def as_bbox(self) -> dict:
        """Bounding box using the key names expected by ``clean_ais_points``."""
        return {
            "lon_min": self.lon_min,
            "lon_max": self.lon_max,
            "lat_min": self.lat_min,
            "lat_max": self.lat_max,
        }

    def corners(self) -> tuple[tuple[float, float], ...]:
        """Closed ring of (longitude, latitude) corners, starting lower-left."""
        return (
            (self.lon_min, self.lat_min),
            (self.lon_max, self.lat_min),
            (self.lon_max, self.lat_max),
            (self.lon_min, self.lat_max),
            (self.lon_min, self.lat_min),
        )

    def area_km2(self) -> float:
        """Spherical area of the lon/lat rectangle, in square kilometres."""
        dlon = math.radians(self.lon_max - self.lon_min)
        solid_angle = dlon * (
            math.sin(math.radians(self.lat_max))
            - math.sin(math.radians(self.lat_min))
        )
        return EARTH_RADIUS_KM**2 * solid_angle

    def as_wkt(self) -> str:
        """WKT POLYGON in the exact HAIS syntax, longitude before latitude."""
        body = ", ".join(f"{lon} {lat}" for lon, lat in self.corners())
        return f"POLYGON(({body}))"

    def as_geojson_geometry(self) -> dict:
        """GeoJSON Polygon geometry with the same closed coordinate ring."""
        return {
            "type": "Polygon",
            "coordinates": [[[lon, lat] for lon, lat in self.corners()]],
        }

    def as_geojson_feature(self) -> dict:
        """GeoJSON Feature carrying the region name and identification role."""
        return {
            "type": "Feature",
            "properties": {"name": self.name, "role": self.role},
            "geometry": self.as_geojson_geometry(),
        }


# Treated regions inside the Arctic HFO ban area.
LONGYEAR = StudyRegion(
    name="longyear",
    role="treated",
    lon_min=13.5,
    lon_max=17.5,
    lat_min=77.5,
    lat_max=78.75,
)
NORTHCAPE = StudyRegion(
    name="northcape",
    role="treated",
    lon_min=22.5,
    lon_max=25.5,
    lat_min=71.0,
    lat_max=72.0,
)
# Control regions on the open Norwegian Sea, south of the Arctic ban.
NORWEGIAN_SEA = StudyRegion(
    name="norwegian_sea",
    role="control",
    lon_min=6.0,
    lon_max=8.0,
    lat_min=65.5,
    lat_max=66.5,
)
LOFOTEN_WEST = StudyRegion(
    name="lofoten_west",
    role="control",
    lon_min=9.5,
    lon_max=12.0,
    lat_min=66.0,
    lat_max=67.0,
)

# Treated areas first, then control areas, matching the HAIS form order.
HAIS_REGIONS: tuple[StudyRegion, ...] = (
    LONGYEAR,
    NORTHCAPE,
    NORWEGIAN_SEA,
    LOFOTEN_WEST,
)
TREATED_REGIONS: tuple[StudyRegion, ...] = (LONGYEAR, NORTHCAPE)
CONTROL_REGIONS: tuple[StudyRegion, ...] = (NORWEGIAN_SEA, LOFOTEN_WEST)


def total_area_km2(regions: tuple[StudyRegion, ...] = HAIS_REGIONS) -> float:
    """Sum the spherical areas of a set of regions."""
    return sum(region.area_km2() for region in regions)


def validate_hais_limits(
    regions: tuple[StudyRegion, ...] = HAIS_REGIONS,
) -> None:
    """Raise ValueError if the regions breach the HAIS count or area limits."""
    if len(regions) > MAX_REGION_COUNT:
        raise ValueError(
            f"HAIS allows at most {MAX_REGION_COUNT} regions, got {len(regions)}."
        )
    total = total_area_km2(regions)
    if total > MAX_TOTAL_AREA_KM2:
        raise ValueError(
            f"Combined area {total:.0f} km2 exceeds the HAIS limit "
            f"{MAX_TOTAL_AREA_KM2:.0f} km2."
        )


def region_bboxes() -> dict[str, dict]:
    """Map every region name to its loader-ready bounding box."""
    return {region.name: region.as_bbox() for region in HAIS_REGIONS}


def geojson_feature_collection() -> dict:
    """Bundle all regions into one GeoJSON FeatureCollection."""
    return {
        "type": "FeatureCollection",
        "features": [region.as_geojson_feature() for region in HAIS_REGIONS],
    }


def grid_coordinates(low: float, high: float, step: float = 0.25) -> np.ndarray:
    """Return grid positions on a fixed step, rounded to avoid float drift."""
    n = int(round((high - low) / step))
    return np.round(low + step * np.arange(n + 1), 3)


def region_grid_frame(
    regions: tuple[StudyRegion, ...] = HAIS_REGIONS,
    step: float = 0.25,
) -> pd.DataFrame:
    """Build the full fixed-step grid table for every study region.

    Each row is one grid node with its stable cell identifier, parent region
    and treatment role. The regions are gridded separately, so the table omits
    cells over the land and open water that lie between the four shipping
    nodes. The grid table is the spatial frame passed to the streaming AIS
    loader.
    """
    from arctic_agent.did.data import _cell_id

    parts = []
    for region in regions:
        lons = grid_coordinates(region.lon_min, region.lon_max, step)
        lats = grid_coordinates(region.lat_min, region.lat_max, step)
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        frame = pd.DataFrame({
            "longitude": lon_grid.ravel(),
            "latitude": lat_grid.ravel(),
        })
        frame["unit_id"] = _cell_id(frame["latitude"], frame["longitude"])
        frame["region"] = region.name
        frame["role"] = region.role
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)
