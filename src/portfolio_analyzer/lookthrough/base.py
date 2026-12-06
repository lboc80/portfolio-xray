"""Shared types of the look-through package."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

__all__ = ["HOLDING_COLUMNS", "HoldingsTable"]

HOLDING_COLUMNS = ("name", "isin", "country", "sector", "weight")


@dataclass(frozen=True)
class HoldingsTable:
    """The equity holdings of one fund, normalised.

    ``frame`` has the columns :data:`HOLDING_COLUMNS`: company name, ISIN
    (empty string when the file has none), canonical English country and
    sector (see :mod:`portfolio_analyzer.lookthrough.normalize`) and ``weight``
    in percent, summing to 100 over the equity rows.
    """

    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.frame)
