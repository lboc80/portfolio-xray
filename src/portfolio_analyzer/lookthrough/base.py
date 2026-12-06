"""Shared types of the look-through package."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
import requests

__all__ = [
    "HOLDING_COLUMNS",
    "RESIDUAL_COLUMN",
    "Fetched",
    "HoldingsTable",
    "HttpGet",
    "SourceError",
]

HOLDING_COLUMNS = ("name", "isin", "country", "sector", "weight")
RESIDUAL_COLUMN = "residual"

HttpGet = Callable[..., requests.Response]
"""``portfolio_analyzer.prices.http.http_get``-shaped callable: the issuer
adapters take it as a parameter so tests can substitute it."""


class SourceError(RuntimeError):
    """A holdings source could not deliver usable data (the message says why)."""


@dataclass(frozen=True)
class HoldingsTable:
    """The equity holdings of one fund, normalised.

    ``frame`` has the columns :data:`HOLDING_COLUMNS`: company name, ISIN
    (empty string when the file has none), canonical English country and
    sector (see :mod:`portfolio_analyzer.lookthrough.normalize`) and ``weight``
    in percent, summing to 100 over the equity rows. Sources that carry
    undetailed remainders (static tables, mixes) add a boolean
    :data:`RESIDUAL_COLUMN`.
    """

    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.frame)

    def with_residual(self) -> pd.DataFrame:
        """A copy of the frame with a boolean ``residual`` column (``False``
        where the source did not say)."""
        out = self.frame.copy()
        if RESIDUAL_COLUMN in out:
            out[RESIDUAL_COLUMN] = out[RESIDUAL_COLUMN].eq(True)
        else:
            out[RESIDUAL_COLUMN] = False
        return out


@dataclass(frozen=True)
class Fetched:
    """What a source returns: the holdings and the date the issuer gave them
    (as the issuer wrote it, e.g. ``30-Jun-2025``; ``None`` when unknown)."""

    table: HoldingsTable
    as_of: str | None = None
    note: str | None = None
    """``direct``/``proxy``/``partial`` when the source itself knows (used
    when the configuration does not set one)."""
