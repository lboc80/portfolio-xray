"""Price-source interface.

A :class:`PriceProvider` turns a symbol into a :class:`PriceSeries` or
``None``; it never raises for "no data" and records what happened in its
:class:`~portfolio_analyzer.diagnostics.Diagnostics`. The engine composes
providers through ``prices.panel``; nothing else imports a provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics

__all__ = ["Interval", "Period", "PriceProvider", "PriceSeries"]

Interval = Literal["1d", "1wk", "1mo"]
"""Bar interval: daily, weekly (Monday-labelled), monthly (first of month)."""

Period = str | None
"""Yahoo-style look-back: ``"max"``/``None``, ``"5d"``, ``"6mo"``, ``"10y"``."""


@dataclass(frozen=True)
class PriceSeries:
    """A close-price series with its provenance."""

    series: pd.Series
    """Float values on a tz-naive ``DatetimeIndex``, ascending, no duplicates."""
    symbol: str
    """The key that was requested (ticker or ISIN)."""
    source: str
    """Provider name (``justetf``, ``yahoo``, ``ecb``)."""
    resolved_symbol: str | None = None
    """The symbol actually served when it differs (alternative listing)."""
    currency: str | None = None

    @property
    def label(self) -> str:
        """Legacy-style provenance label, e.g. ``Yahoo (SWDA.MI)``."""
        if self.source == "yahoo":
            return f"Yahoo ({self.resolved_symbol or self.symbol})"
        return {"justetf": "justETF", "ecb": "ECB"}.get(self.source, self.source)

    def __len__(self) -> int:
        return len(self.series)


@runtime_checkable
class PriceProvider(Protocol):
    name: str
    diagnostics: Diagnostics

    def fetch(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> PriceSeries | None:
        """Return the series or ``None`` when the source has no data."""
        ...
