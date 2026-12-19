"""Bunker-price loading for the deterministic solver.

Long-history bunker prices sit behind a subscription on Ship&Bunker or require
a Bloomberg feed, so the robust, reproducible approach is to maintain a local
long-format CSV (date, port, fuel, price) populated from public port pages or a
purchased provider. This loader validates that table and answers point-in-time
price lookups without any scraping logic in the research path.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"date", "port", "fuel", "price"}


class BunkerPriceLoader:
    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        frame = pd.read_csv(self.csv_path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(
                f"Bunker price table is missing columns: {sorted(missing)}"
            )
        frame["date"] = pd.to_datetime(frame["date"])
        frame["price"] = pd.to_numeric(frame["price"])
        self._frame = frame.sort_values("date").reset_index(drop=True)

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame.copy()

    def fuels(self) -> list[str]:
        return sorted(self._frame["fuel"].unique().tolist())

    def price_on(self, day, fuel: str, port: str | None = None) -> float:
        """Return the most recent price at or before ``day`` for one fuel."""
        day = pd.Timestamp(day)
        rows = self._frame[
            (self._frame["date"] <= day)
            & (self._frame["fuel"] == fuel)
        ]
        if port is not None:
            rows = rows[rows["port"] == port]
        if rows.empty:
            raise KeyError(
                f"No bunker price for fuel={fuel}, port={port} on or before {day}"
            )
        return float(rows.iloc[-1]["price"])
