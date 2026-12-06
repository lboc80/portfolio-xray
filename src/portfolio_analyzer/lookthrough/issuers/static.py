"""Hand-entered holdings: the largest names of a fund plus undetailed
remainders by country, taken from the configuration (no network)."""

from __future__ import annotations

import pandas as pd

from portfolio_analyzer.config.models import StaticSource
from portfolio_analyzer.lookthrough.base import (
    HOLDING_COLUMNS,
    RESIDUAL_COLUMN,
    Fetched,
    HoldingsTable,
)
from portfolio_analyzer.lookthrough.normalize import canonical_country, canonical_sector

__all__ = ["fetch", "residual_name"]


def residual_name(country: str) -> str:
    """Label of the undetailed remainder of ``country``."""
    return f"(other holdings not itemised - {country})"


def fetch(source: StaticSource) -> Fetched:
    """The configured table. Weights are percentages of the fund and are not
    renormalised: the residual rows complete the table to 100."""
    sector = canonical_sector(source.sector or "")
    rows = [
        {
            "name": h.name,
            "isin": "",
            "country": canonical_country(h.country),
            "sector": sector,
            "weight": float(h.weight),
            RESIDUAL_COLUMN: False,
        }
        for h in source.holdings
    ]
    for country, weight in source.residuals:
        name = canonical_country(country)
        rows.append(
            {
                "name": residual_name(name),
                "isin": "",
                "country": name,
                "sector": sector,
                "weight": float(weight),
                RESIDUAL_COLUMN: True,
            }
        )
    frame = pd.DataFrame(rows, columns=[*HOLDING_COLUMNS, RESIDUAL_COLUMN])
    return Fetched(HoldingsTable(frame), source.as_of.isoformat() if source.as_of else None)
