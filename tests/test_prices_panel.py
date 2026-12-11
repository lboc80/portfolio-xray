"""Tests and exact regressions for prices.panel (Task 2.5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.cache import SeriesCache
from portfolio_analyzer.prices.ecb import EcbFxProvider
from portfolio_analyzer.prices.fx import eurusd, to_eur
from portfolio_analyzer.prices.justetf import JustEtfProvider
from portfolio_analyzer.prices.panel import (
    SeriesFetcher,
    download_panel,
    estimation_panel,
    model_panel,
)
from portfolio_analyzer.prices.splice import build_extended_panel
from portfolio_analyzer.prices.yahoo import YahooProvider
from portfolio_analyzer.testing.clock import no_sleep
from portfolio_analyzer.testing.fakes import FakeYahoo, activate
from portfolio_analyzer.testing.scenario import ReferenceScenario, reference_scenario
from portfolio_analyzer.testing.universe import ETF_TICKER_BY_ISIN, example_market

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


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        payload["data"], index=pd.to_datetime(payload["index"]), columns=payload["columns"]
    ).astype(float)


# ----------------------------------------------------------------- unit tests
def test_series_fetcher_caching_and_source_order() -> None:
    market = example_market()
    yahoo = FakeYahoo(market)
    diag = Diagnostics()
    cache = SeriesCache()

    # Provider fakes
    y_provider = YahooProvider(diag, sleep=lambda _: None)
    isin_map = {"EUNL.DE": "IE00B4L5Y983"}

    fetcher = SeriesFetcher(
        sources=["justetf", "yahoo"],
        yahoo=y_provider,
        justetf=None,  # justetf not provided -> skips to yahoo
        cache=cache,
        isin_by_ticker=isin_map,
        diagnostics=diag,
    )

    with activate(yahoo, None):
        s1 = fetcher.get("EUNL.DE", period="max", interval="1d")
        assert s1 is not None
        # Second call hits cache
        s2 = fetcher("EUNL.DE", period="max", interval="1d")
        assert s2 is not None
        pd.testing.assert_series_equal(s1, s2)
        # Verify cache has exactly 1 call to yahoo
        assert len(yahoo.calls) == 1


def test_download_panel() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    s1 = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0], index=dates)
    s2 = pd.Series([20.0, 21.0, 22.0, 23.0, 24.0], index=dates)

    data = {"T1": s1, "T2": s2}

    def dummy_fetch(t: str, p: Any = "10y", i: Any = "1d") -> pd.Series | None:
        return data.get(t)

    panel = download_panel(["T1", "T2", "MISSING"], dummy_fetch)
    assert list(panel.columns) == ["T1", "T2"]
    assert len(panel) == 5


def test_model_panel_cuts_years_and_ffill_no_bfill() -> None:
    dates = pd.date_range("2020-01-01", "2025-01-01", freq="D")
    # T1 starts early, T2 starts later (young asset)
    s1 = pd.Series(100.0, index=dates)
    s2 = pd.Series(50.0, index=dates[dates >= "2022-01-01"])

    panel = pd.DataFrame({"T1": s1, "T2": s2})

    # Cutting to 2 years
    p_2y = model_panel(panel, years=2)
    assert p_2y.index[0] >= pd.Timestamp("2025-01-01") - pd.DateOffset(years=2)
    assert not p_2y.isna().any().any()

    # Crucial property: no bfill on whole panel (dates before T2 exists are dropped by dropna)
    p_full = model_panel(panel, years=None)
    assert p_full.index[0] == pd.Timestamp("2022-01-03")  # first weekday: weekends dropped
    assert (p_full.index.day_of_week < 5).all()
    assert len(p_full) == int((s2.index.day_of_week < 5).sum())


def test_estimation_panel_resampling() -> None:
    dates = pd.date_range("2024-01-01", "2024-03-31", freq="B")
    panel = pd.DataFrame({"A": np.arange(len(dates), dtype=float)}, index=dates)

    weekly, freq_w = estimation_panel(panel, weekly=True)
    assert freq_w == 52
    assert all(d.weekday() == 4 for d in weekly.index)  # Friday

    daily, freq_d = estimation_panel(panel, weekly=False)
    assert freq_d == 252
    assert len(daily) == len(panel)


# ------------------------------------------------------------- regression tests
def test_full_and_model_panel_regressions_match_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    diag = Diagnostics()
    tickers = list(ETF_TICKER_BY_ISIN.values())
    isin_by_ticker = {v: k for k, v in ETF_TICKER_BY_ISIN.items()}

    cache = SeriesCache()
    justetf = JustEtfProvider(diag, today=scenario.as_of, sleep=lambda _: None)
    yahoo = YahooProvider(
        diag,
        sleep=lambda _: None,
        alternatives={"EUNL.DE": ["SWDA.MI"]},
    )
    ecb = EcbFxProvider(diag)

    fetcher = SeriesFetcher(
        sources=["justetf", "yahoo"],
        yahoo=yahoo,
        justetf=justetf,
        cache=cache,
        isin_by_ticker=isin_by_ticker,
        spike_threshold=0.08,
        diagnostics=diag,
    )

    with activate(scenario.yahoo, scenario.http), no_sleep():
        fx_daily = eurusd("1d", ecb, yahoo, diag)
        assert fx_daily is not None

        def to_eur_daily(series: pd.Series, ticker: str, interval: Any) -> pd.Series:
            res = to_eur(series, ticker, fx_daily, diagnostics=diag)
            assert res is not None
            return res

        # 1. Build extended panel
        ext_panel, _sources_daily = build_extended_panel(
            tickers,
            fetcher,
            to_eur_daily,
            PROXIES,
            FALLBACKS,
            interval="1d",
            min_months_direct=24,
            use_extension=True,
            diagnostics=diag,
        )
        assert ext_panel is not None

        # 2. Check full panel
        px_full = model_panel(ext_panel, years=None, tickers=tickers)
        expected_full = to_frame(reference["prices"]["full_panel"])

        np.testing.assert_allclose(px_full.to_numpy(), expected_full.to_numpy(), rtol=1e-9)
        assert list(px_full.columns) == list(expected_full.columns)
        assert px_full.index.equals(expected_full.index)

        # 3. Check full estimation panel summary
        px_full_est, freq_full = estimation_panel(px_full, weekly=True)
        assert freq_full == 52
        full_est_summary = reference["prices"]["full_estimation_panel_summary"]
        for col in px_full_est.columns:
            v = px_full_est[col].to_numpy()
            s = full_est_summary[col]
            assert len(v) == s["n"]
            np.testing.assert_allclose(v[:5], s["head"], rtol=1e-9)
            np.testing.assert_allclose(v[-5:], s["tail"], rtol=1e-9)
            np.testing.assert_allclose(float(v.sum()), s["sum"], rtol=1e-9)
            np.testing.assert_allclose(float((v * v).sum()), s["sum_sq"], rtol=1e-9)

        # 4. Check 10y model panel
        px_model_10y = model_panel(ext_panel, years=10, tickers=tickers)
        expected_10y = to_frame(reference["prices"]["model_panel_10y"])

        np.testing.assert_allclose(px_model_10y.to_numpy(), expected_10y.to_numpy(), rtol=1e-9)
        assert list(px_model_10y.columns) == list(expected_10y.columns)
        assert px_model_10y.index.equals(expected_10y.index)

        # 5. Check 10y estimation panel summary
        px_10y_est, freq_10y = estimation_panel(px_model_10y, weekly=True)
        assert freq_10y == reference["prices"]["estimation_frequency"]
        est_summary = reference["prices"]["estimation_panel_10y_summary"]
        for col in px_10y_est.columns:
            v = px_10y_est[col].to_numpy()
            s = est_summary[col]
            assert len(v) == s["n"]
            np.testing.assert_allclose(v[:5], s["head"], rtol=1e-9)
            np.testing.assert_allclose(v[-5:], s["tail"], rtol=1e-9)
            np.testing.assert_allclose(float(v.sum()), s["sum"], rtol=1e-9)
            np.testing.assert_allclose(float((v * v).sum()), s["sum_sq"], rtol=1e-9)

        # 6. Check provenance and alternatives used
        assert fetcher.price_source_by_ticker == reference["prices"]["price_source_by_ticker"]
        assert fetcher.yahoo_symbol_used == reference["prices"]["yahoo_symbol_used"]
