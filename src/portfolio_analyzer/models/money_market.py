"""Measured yield of a money-market fund (legacy v4.10 ``rendimento_monetario``).

A money-market fund earns roughly today's short rate: neither the average since
2008 (years of zero or negative rates) nor the risk-free assumption. The yield
is measured on the last ``window_days`` of prices and used as the single value
for mean-variance, the efficient frontier and the Monte Carlo.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

__all__ = ["MoneyMarketYield", "money_market_yield"]

MIN_OBSERVATIONS = 20
"""A series with this many points or fewer is not used."""
PLAUSIBLE_RANGE = (-0.02, 0.15)
"""Annualised yields outside this open interval are rejected as bad data."""


@dataclass(frozen=True)
class MoneyMarketYield:
    value: float
    """Annualised yield."""
    measured: bool
    """``False`` when the value is the fallback, not a measurement."""
    source: str
    """Human-readable provenance, for diagnostics."""


def money_market_yield(
    prices: pd.Series | None, window_days: int, fallback: float
) -> MoneyMarketYield:
    """Annualised yield between the last price and the last one at least
    ``window_days`` calendar days older, compounded over the actual span.

    Falls back to ``fallback`` (the risk-free rate) when the series is missing
    or too short, has no price old enough, or yields an implausible value.
    """
    reason = "no price series"
    if prices is not None:
        s = prices.dropna()
        if len(s) > MIN_OBSERVATIONS:
            end = s.index[-1]
            base = s[s.index <= end - pd.Timedelta(days=window_days)]
            if len(base):
                days = (end - base.index[-1]).days
                value = float((s.iloc[-1] / base.iloc[-1]) ** (365.0 / days) - 1)
                lo, hi = PLAUSIBLE_RANGE
                if lo < value < hi:
                    span = f"{base.index[-1].date()} -> {end.date()} ({days} days)"
                    return MoneyMarketYield(value, True, f"measured {span}")
                reason = f"implausible yield {value:.1%}"
            else:
                reason = f"history shorter than {window_days} days"
        else:
            reason = f"only {len(s)} prices"
    return MoneyMarketYield(fallback, False, f"{reason}: using the risk-free rate {fallback:.1%}")
