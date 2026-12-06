from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from portfolio_analyzer.prices.base import Interval, Period, PriceSeries
from portfolio_analyzer.prices.cache import CacheKey, SeriesCache, fetch_through


def _series(n: int = 5, start: str = "2025-06-02") -> pd.Series:
    idx = pd.bdate_range(start, periods=n)
    return pd.Series([100.0 + i * 0.25 for i in range(n)], index=idx)


def _price_series(symbol: str = "SPY", n: int = 5) -> PriceSeries:
    return PriceSeries(series=_series(n), symbol=symbol, source="yahoo", currency="USD")


class Clock:
    """Injectable clock advanced by the test."""

    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: int) -> None:
        self.current += timedelta(**kwargs)


KEY: CacheKey = ("SPY", "max", "1d")


# ------------------------------------------------------------------ memory
def test_memo_calls_the_loader_once() -> None:
    cache = SeriesCache()
    calls: list[int] = []

    def loader() -> PriceSeries | None:
        calls.append(1)
        return _price_series()

    assert not cache.contains(KEY)
    with pytest.raises(KeyError):
        cache.get(KEY)
    first = cache.get_or_fetch(KEY, loader)
    second = cache.get_or_fetch(KEY, loader)
    assert calls == [1]
    assert first is not None and second is not None
    pd.testing.assert_series_equal(first.series, second.series)
    assert cache.contains(KEY)


def test_failures_are_memoised_too() -> None:
    cache = SeriesCache()
    calls: list[int] = []

    def failing() -> PriceSeries | None:
        calls.append(1)
        return None

    def must_not_run() -> PriceSeries | None:
        raise AssertionError("loader called for a cached failure")

    assert cache.get_or_fetch(KEY, failing) is None
    assert cache.contains(KEY)
    assert cache.get(KEY) is None
    assert cache.get_or_fetch(KEY, must_not_run) is None
    assert calls == [1]


def test_get_returns_independent_copies() -> None:
    cache = SeriesCache()
    original = _price_series()
    cache.put(KEY, original)
    a = cache.get(KEY)
    b = cache.get(KEY)
    assert a is not None and b is not None
    assert a is not b and a.series is not b.series and a.series is not original.series
    a.series.iloc[0] = -1.0
    assert b.series.iloc[0] == 100.0 and original.series.iloc[0] == 100.0
    c = cache.get(KEY)
    assert c is not None and c.series.iloc[0] == 100.0
    # Metadata is preserved on the copy.
    assert (a.symbol, a.source, a.resolved_symbol, a.currency) == ("SPY", "yahoo", None, "USD")


def test_keys_distinguish_period_and_interval_and_clear() -> None:
    cache = SeriesCache()
    cache.put(("SPY", "max", "1d"), _price_series(n=5))
    cache.put(("SPY", "5y", "1d"), _price_series(n=3))
    cache.put(("SPY", "max", "1wk"), None)
    assert cache.contains(("SPY", "5y", "1d")) and cache.contains(("SPY", "max", "1wk"))
    assert not cache.contains(("SPY", None, "1d"))
    got = cache.get(("SPY", "5y", "1d"))
    assert got is not None and len(got) == 3
    assert cache.get(("SPY", "max", "1wk")) is None
    cache.clear()
    assert not cache.contains(("SPY", "max", "1d")) and not cache.contains(("SPY", "max", "1wk"))


def test_fetch_through_uses_the_legacy_key() -> None:
    cache = SeriesCache()
    calls: list[tuple[str, Period, Interval]] = []

    def fetch(symbol: str, period: Period, interval: Interval) -> PriceSeries | None:
        calls.append((symbol, period, interval))
        return _price_series(symbol) if symbol == "SPY" else None

    assert fetch_through(cache, fetch, "SPY", "10y", "1wk") is not None
    assert fetch_through(cache, fetch, "SPY", "10y", "1wk") is not None
    assert fetch_through(cache, fetch, "NOPE") is None
    assert fetch_through(cache, fetch, "NOPE") is None
    assert calls == [("SPY", "10y", "1wk"), ("NOPE", "max", "1d")]
    assert cache.contains(("SPY", "10y", "1wk")) and cache.contains(("NOPE", "max", "1d"))


# ------------------------------------------------------------------ disk
def test_disk_layer_round_trip(tmp_path: Path) -> None:
    clock = Clock(datetime(2025, 6, 30, 9, 0, 0))
    directory = tmp_path / "prices"
    cache = SeriesCache(directory, ttl_days=1, now=clock)
    key: CacheKey = ("EUNL.DE", "max", "1d")
    stored = PriceSeries(
        series=_series(7),
        symbol="EUNL.DE",
        source="yahoo",
        resolved_symbol="SWDA.MI",
        currency="EUR",
    )
    cache.put(key, stored)

    csv_files = sorted(directory.glob("*.csv"))
    json_files = sorted(directory.glob("*.json"))
    assert len(csv_files) == 1 and len(json_files) == 1
    assert csv_files[0].stem == json_files[0].stem
    assert csv_files[0].name.startswith("EUNL.DE__max__1d-")
    assert csv_files[0].read_text(encoding="utf-8").splitlines()[0] == "date,value"
    meta = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert meta["symbol"] == "EUNL.DE" and meta["source"] == "yahoo"
    assert meta["resolved_symbol"] == "SWDA.MI" and meta["currency"] == "EUR"
    assert meta["period"] == "max" and meta["interval"] == "1d"
    assert meta["stored_at"] == "2025-06-30T09:00:00"

    # A fresh cache instance (empty memory) reads it back from disk.
    fresh = SeriesCache(directory, ttl_days=1, now=clock)
    assert fresh.contains(key)
    loaded = fresh.get(key)
    assert loaded is not None
    pd.testing.assert_series_equal(
        loaded.series, stored.series, check_names=False, check_freq=False
    )
    assert isinstance(loaded.series.index, pd.DatetimeIndex)
    assert loaded.series.dtype == float
    assert (loaded.symbol, loaded.source, loaded.resolved_symbol, loaded.currency) == (
        "EUNL.DE",
        "yahoo",
        "SWDA.MI",
        "EUR",
    )
    loaded.series.iloc[0] = 0.0
    again = fresh.get(key)
    assert again is not None and again.series.iloc[0] == stored.series.iloc[0]


def test_disk_entries_expire_with_the_injected_clock(tmp_path: Path) -> None:
    clock = Clock(datetime(2025, 6, 30, 9, 0, 0))
    cache = SeriesCache(tmp_path, ttl_days=1, now=clock)
    cache.put(KEY, _price_series())

    calls: list[int] = []

    def loader() -> PriceSeries | None:
        calls.append(1)
        return _price_series(n=9)

    clock.advance(hours=23)
    fresh = SeriesCache(tmp_path, ttl_days=1, now=clock)
    assert fresh.contains(KEY)
    got = fresh.get_or_fetch(KEY, loader)
    assert got is not None and len(got) == 5 and calls == []

    clock.advance(hours=2)
    stale = SeriesCache(tmp_path, ttl_days=1, now=clock)
    assert not stale.contains(KEY)
    with pytest.raises(KeyError):
        stale.get(KEY)
    got = stale.get_or_fetch(KEY, loader)
    assert got is not None and len(got) == 9 and calls == [1]
    # The refreshed entry replaced the stale file with a new timestamp.
    meta = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert meta["stored_at"] == "2025-07-01T10:00:00"
    assert SeriesCache(tmp_path, ttl_days=1, now=clock).contains(KEY)


def test_failures_are_not_written_to_disk(tmp_path: Path) -> None:
    cache = SeriesCache(tmp_path, ttl_days=1, now=lambda: datetime(2025, 6, 30))
    cache.put(KEY, None)
    assert cache.contains(KEY) and cache.get(KEY) is None
    assert list(tmp_path.iterdir()) == []
    assert cache.get_or_fetch(("NOPE", "max", "1d"), lambda: None) is None
    assert list(tmp_path.iterdir()) == []
    # A fresh instance does not see the failure: it is memory-only.
    assert not SeriesCache(tmp_path, ttl_days=1, now=lambda: datetime(2025, 6, 30)).contains(KEY)


def test_memory_hit_wins_over_disk(tmp_path: Path) -> None:
    clock = Clock(datetime(2025, 6, 30))
    cache = SeriesCache(tmp_path, ttl_days=1, now=clock)
    cache.put(KEY, _price_series(n=4))
    clock.advance(days=3)  # disk entry is now stale, memory still serves it
    got = cache.get(KEY)
    assert got is not None and len(got) == 4


def test_unsafe_symbols_and_none_period_get_distinct_files(tmp_path: Path) -> None:
    clock = Clock(datetime(2025, 6, 30))
    cache = SeriesCache(tmp_path, ttl_days=1, now=clock)
    cache.put(("EURUSD=X", None, "1d"), _price_series("EURUSD=X", n=2))
    cache.put(("EURUSD=X", "none", "1d"), _price_series("EURUSD=X", n=3))
    cache.put(("a/b:c", "max", "1mo"), _price_series("a/b:c", n=4))
    names = sorted(p.name for p in tmp_path.glob("*.csv"))
    assert len(names) == 3 and all("/" not in n and "=" not in n and ":" not in n for n in names)
    fresh = SeriesCache(tmp_path, ttl_days=1, now=clock)
    a = fresh.get(("EURUSD=X", None, "1d"))
    b = fresh.get(("EURUSD=X", "none", "1d"))
    c = fresh.get(("a/b:c", "max", "1mo"))
    assert a is not None and b is not None and c is not None
    assert (len(a), len(b), len(c)) == (2, 3, 4) and c.symbol == "a/b:c"


def test_corrupt_disk_entry_is_ignored(tmp_path: Path) -> None:
    cache = SeriesCache(tmp_path, ttl_days=1, now=lambda: datetime(2025, 6, 30))
    cache.put(KEY, _price_series())
    for meta in tmp_path.glob("*.json"):
        meta.write_text("{not json", encoding="utf-8")
    assert not SeriesCache(tmp_path, ttl_days=1, now=lambda: datetime(2025, 6, 30)).contains(KEY)
