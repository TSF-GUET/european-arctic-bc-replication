"""Alternative controls and identification sensitivity.

The treated cells enclose ports while the control cells are open-sea transit
areas, so the causal reading depends on which units supply the counterfactual.
This module makes that dependence explicit. It assigns every unit to one of the
four regions from its coordinates, and it then recomputes the cell-month
equal-weighted difference in differences under alternative control and treated
sets. It also runs placebo timing tests inside the pre-event window.

The estimator is the same two-by-two rule used for the headline estimate, so
the only quantity that changes across specifications is the set of units. No
language model and no parametric regression enter this module.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
from pydantic import BaseModel

REGION_BOUNDS = {
    "longyear": ((77.5, 78.75), (13.5, 17.5), True),
    "north_cape": ((71.0, 72.0), (22.5, 25.5), True),
    "norwegian_sea": ((65.5, 66.5), (6.0, 8.0), False),
    "lofoten_west": ((66.0, 67.0), (9.5, 12.0), False),
}


def assign_region(latitude: float, longitude: float) -> str:
    """Map a coordinate to a region name and raise if it falls outside all."""
    for name, ((lat0, lat1), (lon0, lon1), _) in REGION_BOUNDS.items():
        if lat0 <= latitude <= lat1 and lon0 <= longitude <= lon1:
            return name
    raise ValueError(
        f"Coordinate ({latitude}, {longitude}) does not match any region."
    )


def add_region(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the panel with a region column."""
    result = panel.copy()
    coordinates = result[["latitude", "longitude"]].drop_duplicates()
    mapping = {
        (row.latitude, row.longitude): assign_region(row.latitude, row.longitude)
        for row in coordinates.itertuples()
    }
    result["region"] = [
        mapping[(lat, lon)]
        for lat, lon in zip(result["latitude"], result["longitude"])
    ]
    return result


class CellMeans(BaseModel):
    """The four group-period means for one specification."""

    treated_pre: float
    treated_post: float
    control_pre: float
    control_post: float


class ControlSpecResult(BaseModel):
    """The two-by-two estimate for one alternative unit set."""

    specification: str
    treated_regions: list[str]
    control_regions: list[str]
    n_treated_units: int
    n_control_units: int
    att: float
    cell_means: CellMeans


def _cell_mean(frame: pd.DataFrame, treated: bool, post: bool) -> float:
    sub = frame[(frame["treated"] == treated) & (frame["post"] == post)]
    if sub.empty:
        raise ValueError("A group-period cell is empty for this specification.")
    return float(sub["y"].mean())


def att_two_by_two(frame: pd.DataFrame) -> tuple[float, CellMeans]:
    """Cell-month equal-weighted difference in differences."""
    treated_pre = _cell_mean(frame, True, False)
    treated_post = _cell_mean(frame, True, True)
    control_pre = _cell_mean(frame, False, False)
    control_post = _cell_mean(frame, False, True)
    means = CellMeans(
        treated_pre=treated_pre,
        treated_post=treated_post,
        control_pre=control_pre,
        control_post=control_post,
    )
    att = (treated_post - treated_pre) - (control_post - control_pre)
    return att, means


CONTROL_SPECS = [
    ("baseline_both_controls",
     ["longyear", "north_cape"], ["norwegian_sea", "lofoten_west"]),
    ("control_norwegian_sea_only",
     ["longyear", "north_cape"], ["norwegian_sea"]),
    ("control_lofoten_only",
     ["longyear", "north_cape"], ["lofoten_west"]),
    ("treated_longyear_only",
     ["longyear"], ["norwegian_sea", "lofoten_west"]),
    ("treated_north_cape_only",
     ["north_cape"], ["norwegian_sea", "lofoten_west"]),
]


def _unit_count(frame: pd.DataFrame, regions: list[str]) -> int:
    return frame[frame["region"].isin(regions)]["unit_id"].nunique()


def run_control_specs(panel: pd.DataFrame) -> list[ControlSpecResult]:
    """Recompute the estimate under every alternative unit specification."""
    results: list[ControlSpecResult] = []
    for name, treated_regions, control_regions in CONTROL_SPECS:
        keep = panel[
            panel["region"].isin(treated_regions + control_regions)
        ].copy()
        att, means = att_two_by_two(keep)
        results.append(
            ControlSpecResult(
                specification=name,
                treated_regions=treated_regions,
                control_regions=control_regions,
                n_treated_units=_unit_count(keep, treated_regions),
                n_control_units=_unit_count(keep, control_regions),
                att=round(att, 4),
                cell_means=means,
            )
        )
    return results


class PlaceboResult(BaseModel):
    """A two-by-two estimate under a false policy date inside the pre window."""

    placebo_date: str
    att: float
    n_placebo_pre_periods: int
    n_placebo_post_periods: int


def run_placebo_timings(
    panel: pd.DataFrame,
    placebo_dates: list[date],
) -> list[PlaceboResult]:
    """Apply the two-by-two rule with false policy dates before the real event."""
    real_pre = panel[~panel["post"]].copy()
    results: list[PlaceboResult] = []
    for placebo in placebo_dates:
        false_post = real_pre["date"] >= pd.Timestamp(placebo)
        working = real_pre.copy()
        working["post"] = false_post.values
        if not false_post.any() or false_post.all():
            raise ValueError(
                f"Placebo date {placebo} leaves an empty pre or post cell."
            )
        att, _ = att_two_by_two(working)
        results.append(
            PlaceboResult(
                placebo_date=placebo.isoformat(),
                att=round(att, 4),
                n_placebo_pre_periods=int((~false_post).sum()),
                n_placebo_post_periods=int(false_post.sum()),
            )
        )
    return results


class RobustnessStudy(BaseModel):
    """Alternative controls and placebo timings for one panel."""

    control_specs: list[ControlSpecResult]
    placebos: list[PlaceboResult]
    headline_att: float
    att_range_across_specs: tuple[float, float]


def run_robustness_study(
    panel: pd.DataFrame,
    placebo_dates: list[date],
) -> RobustnessStudy:
    """Run the full alternative-control and placebo study."""
    with_region = add_region(panel)
    headline, _ = att_two_by_two(with_region)
    specs = run_control_specs(with_region)
    placebos = run_placebo_timings(with_region, placebo_dates)
    atts = [spec.att for spec in specs]
    return RobustnessStudy(
        control_specs=specs,
        placebos=placebos,
        headline_att=round(headline, 4),
        att_range_across_specs=(round(min(atts), 4), round(max(atts), 4)),
    )
