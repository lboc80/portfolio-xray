"""Regression of the factor beta regression against the legacy.

The numbers come from ``tests/fixtures/reference.json``, produced by the
legacy script on the reference scenario with the clock frozen at 2025-06-30.

``factors.py`` receives already-resolved weekly log-return series; here the
legacy's own per-asset series selection (with its young-listing proxy
fallback) is reproduced with the same ``fetch`` pattern as
``tests/test_prices_splice.py``, using an interval of ``"1wk"`` (not a
resample of an already-weekly series), since the legacy's weekly return is a
*log-return* aggregated by ISO week
(``r.index.to_period("W").groupby(level=0).sum()``), not a price resample.

Unlike every other price consumer in this codebase, that selection does
**not** convert USD-quoted tickers to EUR: it feeds the raw-currency close
straight into the log return. This was confirmed by running the legacy's own
series download under the reference scenario and diffing it
against a EUR-converted version: the converted version differs from
``reference.json`` by a roughly constant ~0.036 per week (the weekly EUR/USD
log return), the unconverted one matches exactly. It mixes an EUR asset
return with a USD-denominated factor/market return in the same regression,
which is a legacy quirk reproduced as-is here, not fixed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.prices.base import Interval, Period
from portfolio_analyzer.prices.cleaning import remove_transient_spikes
from portfolio_analyzer.prices.resample import cut_and_resample
from portfolio_analyzer.risk.factors import factor_betas
from portfolio_analyzer.testing.scenario import ReferenceScenario, reference_scenario

#: The scenario serves this ETF from Yahoo with injected bad data (see
#: ``tests/test_prices_splice.py``).
DIRTY = "QDVE.DE"
#: The cash-like funds of the example portfolio.
CASH_LIKE = {"XEON.DE"}
#: Long-history proxies (mirrors ``tests/test_risk_montecarlo.py``'s
#: ``PROXIES``, confirmed equal to ``reference["legacy_config"]["PROXY_LUNGO"]``):
#: the long-history proxy used for an ETF whose own listing is too young.
LONG_PROXIES: dict[str, str | None] = {
    "EUNL.DE": "URTH",
    "SXR8.DE": "SPY",
    "IS3N.DE": "EEM",
    "XMEU.DE": "IEUR",
    "IUSN.DE": "SCZ",
    "QDVE.DE": "XLK",
    "XEON.DE": None,
    "IS3Q.DE": "QUAL",
}


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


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


def _weekly_log_returns(ticker: str, fetch: Any) -> pd.Series | None:
    """3y weekly log returns of ``ticker``, summed within each ISO week
    (``r.index.to_period("W").groupby(level=0).sum()``) rather than a price
    resample, on an already-weekly-fetched series (period ``"3y"``, interval
    ``"1wk"``). No EUR conversion (see the module docstring)."""
    series = fetch(ticker, "3y", "1wk")
    if series is None or len(series) < 2:
        return None
    r = np.log(series / series.shift(1)).dropna()
    r.index = pd.to_datetime(r.index).to_period("W")
    grouped: pd.Series = r.groupby(level=0).sum()
    return grouped


def _resolve_asset_series(ticker: str, fetch: Any) -> tuple[pd.Series | None, str | None]:
    """Per-asset selection: the ticker's own 3y weekly log returns,
    or its long-history proxy's when the direct history has fewer than 52
    weekly observations (a listing younger than ~1 year). Returns ``(series,
    proxy_used)`` with ``proxy_used`` ``None`` when no fallback was needed."""
    r = _weekly_log_returns(ticker, fetch)
    proxy = LONG_PROXIES.get(ticker)
    if (r is None or len(r) < 52) and proxy:
        rp = _weekly_log_returns(proxy, fetch)
        if rp is not None:
            return rp, proxy
    return r, None


# --------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def factor_inputs(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> tuple[dict[str, pd.Series], dict[str, pd.Series], pd.Series, dict[str, str]]:
    fetch = make_fetch(scenario)
    tickers = list(reference["portfolio"]["etf_values"])

    asset_returns: dict[str, pd.Series] = {}
    fallbacks_used: dict[str, str] = {}
    for t in tickers:
        r, proxy_used = _resolve_asset_series(t, fetch)
        if proxy_used is not None:
            fallbacks_used[t] = proxy_used
        if r is not None:
            asset_returns[t] = r

    proxy_map: dict[str, str] = reference["legacy_config"]["FACTOR_PROXY"]
    factor_returns: dict[str, pd.Series] = {}
    for fname, fproxy in proxy_map.items():
        r = _weekly_log_returns(fproxy, fetch)
        assert r is not None, f"factor proxy {fproxy} ({fname}) has no series"
        factor_returns[fname] = r

    market_ticker: str = reference["legacy_config"]["FACTOR_MARKET_PROXY"]
    market_returns = _weekly_log_returns(market_ticker, fetch)
    assert market_returns is not None

    return asset_returns, factor_returns, market_returns, fallbacks_used


# --------------------------------------------------------------- regressions
def test_no_ticker_needs_the_young_listing_fallback(
    factor_inputs: tuple[dict[str, pd.Series], dict[str, pd.Series], pd.Series, dict[str, str]],
) -> None:
    """All 8 example ETFs listed well before the 3y window ending 2025-06-30
    (the youngest, IUSN.DE, launched 2018-03-27); none needs its
    long-history proxy fallback here, unlike the price-splice tests (which use a
    ``min_months_direct * 5`` = 10y threshold and do exercise it). This is a
    regression guard: if the synthetic universe's start dates ever change so
    that a fallback *is* exercised, this test documents that shift instead of
    silently changing what the factor-beta regression covers.
    """
    _asset_returns, _factor_returns, _market_returns, fallbacks_used = factor_inputs
    assert fallbacks_used == {}


def test_factor_betas_matches_the_legacy(
    factor_inputs: tuple[dict[str, pd.Series], dict[str, pd.Series], pd.Series, dict[str, str]],
    reference: dict[str, Any],
    by_ticker: Any,
) -> None:
    asset_returns, factor_returns, market_returns, _fallbacks_used = factor_inputs
    weights = by_ticker(reference["portfolio"]["etf_values"])

    betas = factor_betas(
        asset_returns, factor_returns, market_returns, weights, cash_like=CASH_LIKE
    )

    expected = reference["factors"]["factor_beta"]
    assert betas.keys() == expected.keys()
    for factor, value in expected.items():
        assert betas[factor] == pytest.approx(value, rel=1e-3)


def test_assets_without_enough_data_get_beta_zero_and_a_diagnostic() -> None:
    from portfolio_analyzer.diagnostics import Diagnostics

    rng = np.random.default_rng(7)
    index = pd.date_range("2020-01-03", periods=120, freq="W-FRI")
    market = pd.Series(rng.normal(0.002, 0.02, 120), index=index)
    factor = pd.Series(rng.normal(0.001, 0.015, 120), index=index)
    asset = 1.2 * factor + 0.5 * market + pd.Series(rng.normal(0, 0.002, 120), index=index)
    diagnostics = Diagnostics()
    betas = factor_betas(
        {"FULL": asset, "SHORT": asset.iloc[:10]},
        {"F": factor},
        market,
        {"FULL": 0.5, "SHORT": 0.3, "MISSING": 0.1, "CASH": 0.1},
        cash_like=["CASH"],
        diagnostics=diagnostics,
    )
    assert betas["F"] == pytest.approx(0.5 * 1.2 / 1.0, abs=0.05)
    assert diagnostics.codes() == ["factor_beta_excluded"]
    assert diagnostics[0].context["excluded"] == ["SHORT", "MISSING"]
