"""Regression of the price repairs and the proxy splice against the legacy.

The numbers come from ``tests/fixtures/reference.json``, produced by the
legacy script on the reference scenario with the clock frozen at 2025-06-30.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import Interval, Period
from portfolio_analyzer.prices.cleaning import remove_transient_spikes
from portfolio_analyzer.prices.resample import cut_and_resample
from portfolio_analyzer.prices.splice import build_extended_panel, extend_with_proxy
from portfolio_analyzer.testing.scenario import ReferenceScenario, reference_scenario
from portfolio_analyzer.testing.universe import ETF_TICKER_BY_ISIN

LEGACY_SOURCE = {"diretto": "direct"}
PROXIES = {
    "EUNL.DE": "URTH",
    "SXR8.DE": "SPY",
    "IS3N.DE": "EEM",
    "XMEU.DE": "IEUR",
    "IUSN.DE": "SCZ",
    "QDVE.DE": "XLK",
    "XEON.DE": None,
    "IS3Q.DE": "QUAL",
}
FALLBACKS = {"EUNL.DE": "IOO", "XMEU.DE": "VGK", "IUSN.DE": "IWM", "IS3Q.DE": "IOO"}
#: The scenario serves this ETF from Yahoo with injected bad data; every other
#: ETF comes from justETF, whose series is the clean synthetic one.
DIRTY = "QDVE.DE"


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def to_series(payload: dict[str, Any]) -> pd.Series:
    """A serialised pandas Series from the fixture."""
    return pd.Series(payload["values"], index=pd.to_datetime(payload["index"]), dtype=float)


def to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        payload["data"], index=pd.to_datetime(payload["index"]), columns=payload["columns"]
    ).astype(float)


def make_fetch(scenario: ReferenceScenario):  # type: ignore[no-untyped-def]
    """Cleaned close series by ticker, like the price layer will provide."""

    def fetch(ticker: str, period: Period = "max", interval: Interval = "1d") -> pd.Series | None:
        if ticker == DIRTY:
            raw = remove_transient_spikes(scenario.yahoo.daily(ticker), ticker)
        elif scenario.market.has(ticker):
            raw = scenario.market.series(ticker)
        else:
            return None
        return cut_and_resample(raw, period, interval)

    return fetch


def make_to_eur(scenario: ReferenceScenario):  # type: ignore[no-untyped-def]
    """The EUR conversion of the legacy run, for the USD proxies of the scenario.

    The rate is rounded to four decimals because that is the precision of the
    ECB CSV the legacy parsed; feeding the raw synthetic rate would shift
    every converted price by some 1e-5 relative.
    """
    usd = {"URTH", "SPY", "EEM", "IEUR", "SCZ", "XLK", "QUAL", "IOO", "VGK", "IWM"}
    rate = scenario.fx.round(4)

    def to_eur(series: pd.Series, ticker: str, interval: Interval) -> pd.Series:
        if ticker not in usd:
            return series
        fx = cut_and_resample(rate, "max", interval)
        assert fx is not None
        idx = pd.DatetimeIndex(series.index)
        aligned = fx.reindex(fx.index.union(idx)).ffill().bfill().reindex(idx)
        out = pd.Series(
            series.to_numpy() / aligned.to_numpy(), index=series.index, name=series.name
        )
        return out.dropna()

    return to_eur


# --------------------------------------------------------------- regressions
def test_spike_removal_matches_the_legacy_cleaned_series(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    d = Diagnostics()
    cleaned = remove_transient_spikes(scenario.yahoo.daily(DIRTY), DIRTY, diagnostics=d)
    expected = to_series(reference["prices"]["sector_direct_cleaned_series"])
    assert cleaned.index.equals(expected.index)
    np.testing.assert_allclose(cleaned.to_numpy(), expected.to_numpy(), rtol=1e-12)
    assert d.codes() == ["spikes_removed"] and d[0].context["count"] == 3


def test_splice_of_the_short_histories_matches_the_legacy_panel(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    panel = to_frame(reference["prices"]["full_panel"])

    d = Diagnostics()
    series, source = extend_with_proxy(
        DIRTY, fetch, to_eur, PROXIES[DIRTY], FALLBACKS.get(DIRTY), "1d", 24, d
    )
    assert source == "extended:XLK"
    assert d.has("level_shifts_repaired")
    assert next(x for x in d if x.code == "level_shifts_repaired").context["count"] == 1
    assert series is not None
    aligned = series.reindex(panel.index.union(series.index)).ffill(limit=5).reindex(panel.index)
    np.testing.assert_allclose(aligned.to_numpy(), panel[DIRTY].to_numpy(), rtol=1e-9)

    small, source_small = extend_with_proxy(
        "IUSN.DE", fetch, to_eur, PROXIES["IUSN.DE"], FALLBACKS["IUSN.DE"], "1d", 24
    )
    assert source_small == "extended:SCZ" and small is not None
    aligned = small.reindex(panel.index.union(small.index)).ffill(limit=5).reindex(panel.index)
    np.testing.assert_allclose(aligned.to_numpy(), panel["IUSN.DE"].to_numpy(), rtol=1e-9)


def test_long_direct_history_is_not_extended(scenario: ReferenceScenario) -> None:
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    series, source = extend_with_proxy(
        "XMEU.DE", fetch, to_eur, PROXIES["XMEU.DE"], FALLBACKS["XMEU.DE"], "1d", 24
    )
    assert source == "direct"
    assert series is not None
    pd.testing.assert_series_equal(series, scenario.market.series("XMEU.DE"), check_names=False)


def test_panel_sources_match_the_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    tickers = list(ETF_TICKER_BY_ISIN.values())
    for interval, key in (("1d", "extension_sources_daily"), ("1mo", "extension_sources_monthly")):
        panel, sources = build_extended_panel(
            tickers,
            fetch,
            to_eur,
            PROXIES,
            FALLBACKS,
            interval,
            24,  # type: ignore[arg-type]
        )
        expected = {
            t: LEGACY_SOURCE.get(s, s.replace("esteso:", "extended:"))
            for t, s in reference["prices"][key].items()
        }
        assert sources == expected
        assert panel is not None and list(panel.columns) == tickers


def test_panel_without_extension_uses_the_direct_series(scenario: ReferenceScenario) -> None:
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    tickers = ["EUNL.DE", "QDVE.DE"]
    panel, sources = build_extended_panel(
        tickers, fetch, to_eur, PROXIES, FALLBACKS, "1d", 24, use_extension=False
    )
    assert sources == dict.fromkeys(tickers, "direct")
    assert panel is not None
    assert panel["QDVE.DE"].first_valid_index() == pd.Timestamp("2015-11-20")


def test_unknown_ticker_has_no_series(scenario: ReferenceScenario) -> None:
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    series, source = extend_with_proxy("ZZZZ.DE", fetch, to_eur, None, None, "1d", 24)
    assert series is None and source is None
    panel, sources = build_extended_panel(["ZZZZ.DE"], fetch, to_eur, {}, {}, "1d", 24)
    assert panel is None and sources == {"ZZZZ.DE": "n/a"}


def test_proxy_only_when_there_is_no_direct_history(scenario: ReferenceScenario) -> None:
    to_eur = make_to_eur(scenario)

    def fetch(ticker: str, period: Period = "max", interval: Interval = "1d") -> pd.Series | None:
        if ticker == "NEW.DE":
            return None
        return cut_and_resample(scenario.market.series(ticker), period, interval)

    series, source = extend_with_proxy("NEW.DE", fetch, to_eur, "XLK", None, "1d", 24)
    assert source == "proxy:XLK" and series is not None
    assert len(series) == len(scenario.market.series("XLK"))
