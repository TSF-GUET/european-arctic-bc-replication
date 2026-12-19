"""Data-quality checks for ingested environmental and panel data.

The functions operate on plain numpy arrays and pandas objects so they can be
tested without any downloaded file. They quantify missing/flagged cells,
verify physical ranges while treating documented special flags separately,
check time-series continuity, and summarise panel completeness. Each run
returns a :class:`QualityReport` with individual checks and an overall verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class QualityCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class QualityReport:
    checks: list[QualityCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


def missing_fraction(values: np.ndarray, missing_flags=(255, 254)) -> float:
    """Fraction of cells carrying a missing/land/flag marker or NaN."""
    array = np.asarray(values).astype(float).ravel()
    flagged = np.isnan(array)
    for flag in missing_flags:
        flagged |= array == flag
    return float(flagged.mean()) if array.size else 1.0


def physical_cell_fraction(
    values: np.ndarray, special_flags=(255, 254)
) -> float:
    """Fraction of cells holding physical values rather than fill/land flags."""
    array = np.asarray(values).astype(float).ravel()
    mask = ~np.isnan(array)
    for flag in special_flags:
        mask &= array != flag
    return float(mask.mean()) if array.size else 0.0


def physical_fraction_in_range(
    values: np.ndarray, low: float, high: float, special_flags=(255, 254)
) -> float:
    """Among non-flagged cells, the fraction lying within [low, high]."""
    array = np.asarray(values).astype(float).ravel()
    mask = ~np.isnan(array)
    for flag in special_flags:
        mask &= array != flag
    if not mask.any():
        return 0.0
    valid = array[mask]
    return float(((valid >= low) & (valid <= high)).mean())


def check_time_continuity(dates, expected_freq: str = "D") -> QualityCheck:
    index = pd.DatetimeIndex(sorted(pd.to_datetime(list(dates))))
    if index.empty:
        return QualityCheck("time continuity", False, "No dates provided.")
    expected = pd.date_range(index.min(), index.max(), freq=expected_freq)
    missing = expected.difference(index)
    return QualityCheck(
        "time continuity",
        missing.empty,
        f"{len(missing)} missing {expected_freq} timestamps"
        if missing.size
        else f"Continuous {expected_freq} series, {len(index)} points.",
    )


def assess_concentration(
    values: np.ndarray, special_flags=(255, 254)
) -> QualityReport:
    """Assess a sea-ice concentration grid.

    The polar-stereographic rectangle is roughly half off-grid fill, so the
    coverage check verifies a minimum share of physical ocean cells rather than
    demanding a low fill rate; the range check then validates those cells.
    """
    report = QualityReport()
    coverage = physical_cell_fraction(values, special_flags)
    report.checks.append(
        QualityCheck(
            "grid coverage",
            coverage >= 0.30,
            f"Physical ocean cells = {coverage:.3f} of grid "
            f"(fill/land = {1 - coverage:.3f}).",
        )
    )
    in_range = physical_fraction_in_range(values, 0.0, 1.0, special_flags)
    report.checks.append(
        QualityCheck(
            "physical range",
            in_range >= 0.99,
            f"{in_range:.4f} of physical cells lie in [0, 1].",
        )
    )
    return report


def assess_panel(frame: pd.DataFrame, required: set[str]) -> QualityReport:
    """Assess a long-format panel for completeness and null content."""
    report = QualityReport()
    absent = required - set(frame.columns)
    report.checks.append(
        QualityCheck(
            "required columns",
            not absent,
            f"Missing columns: {sorted(absent)}" if absent else "All columns present.",
        )
    )
    if not absent:
        null_rate = float(frame[list(required)].isna().mean().mean())
        report.checks.append(
            QualityCheck(
                "null rate",
                null_rate <= 0.1,
                f"Mean null rate across required columns = {null_rate:.4f}.",
            )
        )
    return report
