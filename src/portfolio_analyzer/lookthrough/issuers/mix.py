"""A weighted combination of other sources (e.g. a fund that is 60 % one
index and 40 % another)."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from portfolio_analyzer.config.models import HoldingsSource, MixSource
from portfolio_analyzer.lookthrough.base import Fetched, HoldingsTable

__all__ = ["fetch"]


def fetch(source: MixSource, fetch_one: Callable[[HoldingsSource], Fetched]) -> Fetched:
    """Fetch every part with ``fetch_one`` and scale its weights by the part's
    share. The result is the concatenation (shares are not renormalised, so a
    mix summing to less than 1 leaves the rest undetailed); the date is the
    first one any part reported."""
    parts: list[pd.DataFrame] = []
    dates: list[str | None] = []
    for part in source.parts:
        fetched = fetch_one(part.source)
        frame = fetched.table.with_residual()
        frame["weight"] = frame["weight"] * float(part.weight)
        parts.append(frame)
        dates.append(fetched.as_of)
    merged = pd.concat(parts, ignore_index=True)
    return Fetched(HoldingsTable(merged), next((d for d in dates if d), None))
