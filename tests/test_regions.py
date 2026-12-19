"""Offline unit tests for the European Arctic HAIS study regions.

The tests validate the bounding-box, WKT, area and GeoJSON conversions used
both by the HAIS request form and the local loaders, and they confirm that the
treated and control rectangles stay within the HAIS count and area limits and
do not overlap.
"""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from arctic_agent.data import (  # noqa: E402
    CONTROL_REGIONS,
    HAIS_REGIONS,
    MAX_REGION_COUNT,
    MAX_TOTAL_AREA_KM2,
    TREATED_REGIONS,
    StudyRegion,
    geojson_feature_collection,
    grid_coordinates,
    region_bboxes,
    region_grid_frame,
    total_area_km2,
    validate_hais_limits,
)


def _overlaps(first: StudyRegion, second: StudyRegion) -> bool:
    """True when two closed rectangles share any interior area."""
    lat_overlap = min(first.lat_max, second.lat_max) > max(
        first.lat_min, second.lat_min
    )
    lon_overlap = min(first.lon_max, second.lon_max) > max(
        first.lon_min, second.lon_min
    )
    return lat_overlap and lon_overlap


class StudyRegionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.region = StudyRegion(
            name="demo",
            role="treated",
            lon_min=10.0,
            lon_max=20.0,
            lat_min=70.0,
            lat_max=75.0,
        )

    def test_invalid_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            StudyRegion("bad", "treated", 20.0, 10.0, 70.0, 75.0)
        with self.assertRaises(ValueError):
            StudyRegion("bad", "treated", 10.0, 20.0, 75.0, 70.0)
        with self.assertRaises(ValueError):
            StudyRegion("bad", "treated", 190.0, 200.0, 70.0, 75.0)

    def test_bbox_uses_loader_keys(self) -> None:
        bbox = self.region.as_bbox()
        self.assertEqual(
            set(bbox), {"lon_min", "lon_max", "lat_min", "lat_max"}
        )
        self.assertEqual(bbox["lon_min"], 10.0)
        self.assertEqual(bbox["lat_max"], 75.0)

    def test_wkt_is_closed_and_orders_lon_first(self) -> None:
        wkt = self.region.as_wkt()
        self.assertTrue(wkt.startswith("POLYGON(("))
        self.assertTrue(wkt.endswith("))"))
        first = "10.0 70.0"
        self.assertIn(first, wkt)
        self.assertEqual(wkt.count(first), 2)
        self.assertIn("20.0 75.0", wkt)

    def test_geojson_geometry_is_closed(self) -> None:
        geometry = self.region.as_geojson_geometry()
        self.assertEqual(geometry["type"], "Polygon")
        ring = geometry["coordinates"][0]
        self.assertEqual(ring[0], ring[-1])
        self.assertEqual(len(ring), 5)
        self.assertEqual(ring[0], [10.0, 70.0])

    def test_geojson_feature_carries_metadata(self) -> None:
        feature = self.region.as_geojson_feature()
        self.assertEqual(feature["type"], "Feature")
        self.assertEqual(feature["properties"]["name"], "demo")
        self.assertEqual(feature["properties"]["role"], "treated")

    def test_area_is_positive_and_finite(self) -> None:
        area = self.region.area_km2()
        self.assertTrue(area > 0)
        self.assertTrue(area < 5_000_000)
        # A wider rectangle at the same latitude must have a larger area.
        wider = StudyRegion("w", "treated", 10.0, 25.0, 70.0, 75.0)
        self.assertGreater(wider.area_km2(), area)

    def test_edges_align_to_quarter_degree_grid(self) -> None:
        for region in HAIS_REGIONS:
            for edge in (
                region.lon_min,
                region.lon_max,
                region.lat_min,
                region.lat_max,
            ):
                self.assertAlmostEqual(edge % 0.25, 0.0)


class RegionCollectionTests(unittest.TestCase):
    def test_four_regions_within_hais_count_limit(self) -> None:
        self.assertEqual(len(HAIS_REGIONS), 4)
        self.assertLessEqual(len(HAIS_REGIONS), MAX_REGION_COUNT)

    def test_treated_and_control_partition(self) -> None:
        self.assertEqual(len(TREATED_REGIONS), 2)
        self.assertEqual(len(CONTROL_REGIONS), 2)
        names = {region.name for region in HAIS_REGIONS}
        self.assertEqual(
            names,
            {region.name for region in TREATED_REGIONS}
            | {region.name for region in CONTROL_REGIONS},
        )

    def test_regions_do_not_overlap(self) -> None:
        for index, first in enumerate(HAIS_REGIONS):
            for second in HAIS_REGIONS[index + 1:]:
                self.assertFalse(
                    _overlaps(first, second),
                    msg=f"{first.name} overlaps {second.name}",
                )

    def test_combined_area_within_hais_limit(self) -> None:
        total = total_area_km2()
        self.assertGreater(total, 0)
        self.assertLessEqual(total, MAX_TOTAL_AREA_KM2)

    def test_validate_hais_limits_accepts_default_regions(self) -> None:
        validate_hais_limits(HAIS_REGIONS)  # must not raise

    def test_validate_hais_limits_rejects_oversize(self) -> None:
        big = StudyRegion("big", "treated", -100.0, 100.0, 60.0, 85.0)
        with self.assertRaises(ValueError):
            validate_hais_limits((big,))

    def test_validate_hais_limits_rejects_too_many(self) -> None:
        many = tuple(
            StudyRegion(f"r{i}", "control", 0.0, 1.0, 60.0, 61.0)
            for i in range(MAX_REGION_COUNT + 1)
        )
        with self.assertRaises(ValueError):
            validate_hais_limits(many)

    def test_region_bboxes_mapping(self) -> None:
        bboxes = region_bboxes()
        self.assertEqual(set(bboxes), {r.name for r in HAIS_REGIONS})
        for region in HAIS_REGIONS:
            self.assertEqual(bboxes[region.name], region.as_bbox())

    def test_feature_collection_structure(self) -> None:
        collection = geojson_feature_collection()
        self.assertEqual(collection["type"], "FeatureCollection")
        self.assertEqual(len(collection["features"]), len(HAIS_REGIONS))
        for feature in collection["features"]:
            self.assertEqual(feature["type"], "Feature")


class RegionGridTests(unittest.TestCase):
    def test_grid_coordinates_count_and_edges(self) -> None:
        coords = grid_coordinates(13.5, 17.5, 0.25)
        # Four-degree span at 0.25 gives 16 intervals and 17 nodes.
        self.assertEqual(len(coords), 17)
        self.assertEqual(coords[0], 13.5)
        self.assertEqual(coords[-1], 17.5)
        for value in coords:
            self.assertAlmostEqual(value % 0.25, 0.0)

    def test_grid_frame_cell_counts_per_region(self) -> None:
        grid = region_grid_frame()
        expected = {
            "longyear": 17 * 6,
            "northcape": 13 * 5,
            "norwegian_sea": 9 * 5,
            "lofoten_west": 11 * 5,
        }
        counts = grid.groupby("region").size()
        for name, count in expected.items():
            self.assertEqual(counts[name], count)
        self.assertEqual(len(grid), sum(expected.values()))

    def test_grid_frame_identifiers_unique_and_located(self) -> None:
        grid = region_grid_frame()
        self.assertEqual(grid["unit_id"].nunique(), len(grid))
        for region in HAIS_REGIONS:
            nodes = grid[grid["region"] == region.name]
            self.assertTrue(
                nodes["longitude"].between(
                    region.lon_min, region.lon_max
                ).all()
            )
            self.assertTrue(
                nodes["latitude"].between(
                    region.lat_min, region.lat_max
                ).all()
            )
            self.assertEqual(nodes["role"].unique().tolist(), [region.role])


if __name__ == "__main__":
    unittest.main()
