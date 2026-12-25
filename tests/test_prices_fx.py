"""ECB rate, Yahoo fallback and EUR conversion, with the legacy regression."""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.prices.ecb import EcbFxProvider
from portfolio_xray.prices.fx import eurusd, quote_currency, to_eur
from portfolio_xray.prices.yahoo import YahooProvider
from portfolio_xray.testing.fakes import FakeHttp, FakeYahoo, activate, ecb_route
from portfolio_xray.testing.scenario import ReferenceScenario, reference_scenario
from portfolio_xray.testing.universe import FX_KEY, example_market


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def series_summary(s: pd.Series) -> dict[str, Any]:
    """The summary shape stored in the fixture."""
    v = s.to_numpy(dtype=float)
    return {
        "n": len(s),
        "first_date": pd.Timestamp(s.index[0]).strftime("%Y-%m-%d"),
        "last_date": pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d"),
        "sum": float(v.sum()),
        "sum_sq": float((v * v).sum()),
        "head": v[:5].tolist(),
        "tail": v[-5:].tolist(),
    }


# --------------------------------------------------------------- ECB
def test_ecb_daily_series_parses_the_csv(scenario: ReferenceScenario) -> None:
    with activate(None, scenario.http):
        provider = EcbFxProvider()
        daily = provider.daily()
        assert daily is not None
        assert pd.Timestamp(daily.index[0]) == pd.Timestamp("1999-01-04")
        np.testing.assert_allclose(daily.to_numpy(), scenario.fx.round(4).to_numpy())
        assert provider.daily() is daily  # memoised
        assert provider.diagnostics.codes() == []


def test_ecb_short_series_is_rejected(scenario: ReferenceScenario) -> None:
    http = FakeHttp()
    ecb_route(http, scenario.fx.head(10))
    with activate(None, http):
        provider = EcbFxProvider()
        assert provider.daily() is None
        assert provider.diagnostics.codes() == ["ecb_unavailable"]


def test_ecb_unavailable(scenario: ReferenceScenario) -> None:
    http = FakeHttp()
    ecb_route(http, scenario.fx, available=False)
    with activate(None, http):
        provider = EcbFxProvider()
        assert provider.fetch("EURUSD", "max", "1d") is None
        assert provider.diagnostics.has("ecb_unavailable")


def test_ecb_started_in_the_background_gives_the_same_series(
    scenario: ReferenceScenario,
) -> None:
    http = FakeHttp()
    ecb_route(http, scenario.fx, available=False)
    with activate(None, http):
        provider = EcbFxProvider()
        provider.start()
        provider.start()  # a second start does nothing
        assert provider.daily() is None
    # the warning is emitted once, by the thread that asked for the series
    assert provider.diagnostics.codes() == ["ecb_unavailable"]
    with activate(None, scenario.http):
        provider = EcbFxProvider()
        provider.start()
        daily = provider.daily()
    assert daily is not None
    np.testing.assert_allclose(daily.to_numpy(), scenario.fx.round(4).to_numpy())


def test_ecb_series_is_reused_from_the_cache_file(
    scenario: ReferenceScenario, tmp_path: Path
) -> None:
    cache = tmp_path / "eurusd.csv"
    with activate(None, scenario.http):
        first = EcbFxProvider(cache_file=cache).daily()
    assert first is not None and cache.is_file()
    down = FakeHttp()
    ecb_route(down, scenario.fx, available=False)
    with activate(None, down):
        provider = EcbFxProvider(cache_file=cache)
        again = provider.daily()
    assert again is not None and provider.diagnostics.codes() == []
    pd.testing.assert_series_equal(again, first)


def test_ecb_stale_or_damaged_cache_is_ignored(scenario: ReferenceScenario, tmp_path: Path) -> None:
    cache = tmp_path / "eurusd.csv"
    cache.write_text("date,value\n2000-01-03,1.0\n")  # too short to be used
    with activate(None, scenario.http):
        assert EcbFxProvider(cache_file=cache).daily() is not None
    hours_ago = time.time() - 13 * 3600
    os.utime(cache, (hours_ago, hours_ago))
    down = FakeHttp()
    ecb_route(down, scenario.fx, available=False)
    with activate(None, down):
        provider = EcbFxProvider(cache_file=cache)
        assert provider.daily() is None  # stale: the ECB was asked, and is down
    assert provider.diagnostics.codes() == ["ecb_unavailable"]


# --------------------------------------------------------------- eurusd()
def test_eurusd_regression_against_the_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    with activate(scenario.yahoo, scenario.http):
        daily = eurusd("1d", EcbFxProvider(), None)
        monthly = eurusd("1mo", EcbFxProvider(), None)
    assert daily is not None and monthly is not None
    got, want = series_summary(daily), reference["prices"]["fx_eurusd_summary"]
    # pytest.approx rejects nested containers (head/tail are lists), so compare field by field
    for key in ("n", "first_date", "last_date"):
        assert got[key] == want[key], key
    for key in ("sum", "sum_sq", "head", "tail"):
        assert got[key] == pytest.approx(want[key]), key

    expected = reference["prices"]["fx_eurusd_monthly"]
    assert [pd.Timestamp(d).strftime("%Y-%m-%d") for d in monthly.index] == expected["index"]
    np.testing.assert_allclose(monthly.to_numpy(), expected["values"], rtol=1e-12)


def test_eurusd_falls_back_to_yahoo() -> None:
    market = example_market()
    fx = market.fx_series(FX_KEY, date(1999, 1, 4), 1.15, 0.08)
    http = FakeHttp()
    ecb_route(http, fx, available=False)
    yahoo_fake = FakeYahoo(market, extra={FX_KEY: fx})
    d = Diagnostics()
    with activate(yahoo_fake, http):
        out = eurusd("1d", EcbFxProvider(), YahooProvider(), d)
    assert out is not None
    np.testing.assert_allclose(out.to_numpy(), fx.to_numpy(), rtol=1e-12)
    assert d.has("fx_fallback_yahoo")
    assert [c[0] for c in yahoo_fake.calls] == [FX_KEY]


def test_eurusd_without_any_source() -> None:
    assert eurusd("1d", None, None) is None


# --------------------------------------------------------------- to_eur()
def test_to_eur_divides_by_the_rate() -> None:
    idx = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.Series([2.0, 2.0, 2.0], index=idx, name="SPY")
    fx = pd.Series([1.25, 1.25, 1.25], index=idx)
    out = to_eur(prices, "SPY", fx)
    assert out is not None
    assert list(out) == [1.6, 1.6, 1.6] and out.name == "SPY"


def test_to_eur_aligns_a_sparser_rate() -> None:
    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.Series(2.0, index=idx, name="SPY")
    fx = pd.Series([1.25], index=pd.DatetimeIndex(["2024-01-03"]))
    out = to_eur(prices, "SPY", fx)
    assert out is not None and list(out) == [1.6] * 5  # ffill then bfill, like the legacy


def test_to_eur_passes_through_what_it_cannot_convert() -> None:
    idx = pd.bdate_range("2024-01-01", periods=2)
    prices = pd.Series(2.0, index=idx, name="X")
    fx = pd.Series(1.25, index=idx)
    assert to_eur(prices, "EUNL.DE", fx) is prices  # already EUR
    assert to_eur(prices, "SPY", fx, enabled=False) is prices
    assert to_eur(None, "SPY", fx) is None

    d = Diagnostics()
    seen: set[str] = set()
    assert to_eur(prices, "X.SW", None, diagnostics=d, seen=seen) is prices
    assert to_eur(prices, "X.SW", None, diagnostics=d, seen=seen) is prices
    assert d.codes() == ["fx_unsupported_currency"]  # recorded once per run

    d = Diagnostics()
    seen = set()
    assert to_eur(prices, "SPY", None, diagnostics=d, seen=seen) is prices
    assert to_eur(prices, "IOO", None, diagnostics=d, seen=seen) is prices
    assert d.codes() == ["fx_missing"]


def test_quote_currency_rules() -> None:
    assert quote_currency("SPY") == "USD"
    assert quote_currency("EUNL.DE") == "EUR"
    assert quote_currency("IWVL.L") == "USD"
    assert quote_currency("IWVL.L", {"IWVL.L": "GBP"}) == "GBP"
    assert quote_currency("X.SW") == "CHF"
