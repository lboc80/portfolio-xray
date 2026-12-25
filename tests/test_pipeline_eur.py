"""The held funds' own daily series reach mark-to-market and the stress
replay in euro, converted once."""

from __future__ import annotations

import pandas as pd

from portfolio_xray.pipeline import _last_close, _stress_candidates
from portfolio_xray.prices.base import Interval, Period, PriceSeries

_DAYS = pd.date_range("2026-12-21", periods=3, freq="D")


class _Fetcher:
    def __init__(self, source: str) -> None:
        self.source = source

    def fetch(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> PriceSeries | None:
        if symbol == "MISSING":
            return None
        return PriceSeries(pd.Series([10.0, 11.0, 12.0], index=_DAYS), symbol, self.source)

    def get(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> pd.Series | None:
        found = self.fetch(symbol, period, interval)
        return None if found is None else found.series.copy()


def _halve(calls: list[tuple[str, Interval]]):  # type: ignore[no-untyped-def]
    def to_eur(series: pd.Series, ticker: str, interval: Interval) -> pd.Series:
        calls.append((ticker, interval))
        return series / 2

    return to_eur


def test_last_close_of_a_yahoo_series_is_converted() -> None:
    calls: list[tuple[str, Interval]] = []
    assert _last_close(_Fetcher("yahoo"), "IWDA", _halve(calls)) == 6.0  # type: ignore[arg-type]
    assert calls == [("IWDA", "1d")]


def test_last_close_of_a_justetf_series_is_not_converted_again() -> None:
    calls: list[tuple[str, Interval]] = []
    assert _last_close(_Fetcher("justetf"), "IWDA", _halve(calls)) == 12.0  # type: ignore[arg-type]
    assert calls == []


def test_stress_direct_candidate_is_in_euro() -> None:
    calls: list[tuple[str, Interval]] = []
    out = dict(_stress_candidates("IWDA", _Fetcher("yahoo"), _halve(calls), None, None))  # type: ignore[arg-type]
    direct = out["direct"]
    assert direct is not None and direct.iloc[-1] == 6.0
    assert calls == [("IWDA", "1d")]


def test_stress_direct_candidate_missing_stays_missing() -> None:
    out = dict(_stress_candidates("MISSING", _Fetcher("yahoo"), _halve([]), None, None))  # type: ignore[arg-type]
    assert out["direct"] is None
