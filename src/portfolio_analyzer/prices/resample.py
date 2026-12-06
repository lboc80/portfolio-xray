"""Period cut and bar resampling shared by every price source.

Legacy ``_taglia_e_ricampiona``: the period is measured back from the last
observation of the series (not from today), daily → weekly bars are labelled
by the Monday that opens the week (Yahoo convention), monthly bars by the
first calendar day of the month.
"""

from __future__ import annotations

import re

import pandas as pd

from portfolio_analyzer.prices.base import Interval, Period

__all__ = ["cut_and_resample", "cut_period", "resample"]

_PERIOD_RE = re.compile(r"(\d+)([dmy])")


def cut_period(series: pd.Series, period: Period) -> pd.Series:
    """Keep the observations after ``last - period`` (``Nd`` adds 3 calendar
    days of slack, like the legacy)."""
    if period in (None, "max") or len(series) == 0:
        return series
    m = _PERIOD_RE.match(str(period))
    if not m:
        return series
    n, unit = int(m.group(1)), m.group(2)
    delta = {
        "d": pd.DateOffset(days=n + 3),
        "m": pd.DateOffset(months=n),
        "y": pd.DateOffset(years=n),
    }[unit]
    cut: pd.Series = series[series.index >= series.index[-1] - delta]
    return cut


def resample(series: pd.Series, interval: Interval) -> pd.Series:
    """Daily → weekly (``W-MON``, label/closed left) or monthly (``MS``) bars."""
    if interval == "1wk":
        return series.resample("W-MON", label="left", closed="left").last().dropna()
    if interval == "1mo":
        return series.resample("MS").last().dropna()
    return series


def cut_and_resample(
    series: pd.Series | None, period: Period, interval: Interval
) -> pd.Series | None:
    """The legacy ``_taglia_e_ricampiona``: cut, then resample; ``None`` when
    nothing is left."""
    if series is None or len(series) == 0:
        return None
    out = resample(cut_period(series.copy(), period), interval)
    return out if len(out) else None
