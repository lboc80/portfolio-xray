from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.testing.fakes import (
    FakeHttp,
    FakeYahoo,
    activate,
    cut_period,
    ecb_route,
    justetf_routes,
    resample_like_yahoo,
)
from portfolio_analyzer.testing.synthetic import inject_transient_spike
from portfolio_analyzer.testing.universe import AS_OF, FX_KEY, example_market


@pytest.fixture(scope="module")
def market():  # type: ignore[no-untyped-def]
    return example_market()


def _legacy_close(raw: pd.DataFrame) -> pd.Series:
    """Extraction exactly as the legacy script does it."""
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        s = raw["Adj Close"] if "Adj Close" in lvl0 else raw["Close"]
    else:
        s = raw["Adj Close"] if "Adj Close" in raw.columns else raw["Close"]
    if hasattr(s, "columns"):
        s = s.iloc[:, 0]
    return s.dropna()


def test_yahoo_frame_has_yfinance_shape(market) -> None:  # type: ignore[no-untyped-def]
    yahoo = FakeYahoo(market)
    raw = yahoo.download("SPY", period="max", interval="1d", progress=False, auto_adjust=True)
    assert isinstance(raw.columns, pd.MultiIndex)
    assert list(raw.columns.get_level_values(0)) == ["Open", "High", "Low", "Close", "Volume"]
    close = _legacy_close(raw)
    pd.testing.assert_series_equal(close, market.series("SPY"), check_names=False)
    assert yahoo.calls == [("SPY", "max", "1d")]


def test_yahoo_period_and_interval(market) -> None:  # type: ignore[no-untyped-def]
    yahoo = FakeYahoo(market)
    weekly = _legacy_close(yahoo.download("SPY", period="5y", interval="1wk"))
    assert weekly.index[0] >= pd.Timestamp(AS_OF) - pd.DateOffset(years=5) - pd.Timedelta(days=7)
    assert all(d.weekday() == 0 for d in weekly.index)
    monthly = _legacy_close(yahoo.download("SPY", period="max", interval="1mo"))
    assert all(d.day == 1 for d in monthly.index)
    five = _legacy_close(yahoo.download("SPY", period="5d", interval="1d"))
    assert len(five) == 5 and five.index[-1] == pd.Timestamp(AS_OF)


def test_yahoo_unavailable_and_flaky(market) -> None:  # type: ignore[no-untyped-def]
    yahoo = FakeYahoo(market, unavailable={"SPY"}, flaky={"EEM": 2})
    assert yahoo.download("SPY").empty
    assert "delisted" in yahoo.errors["SPY"]
    assert yahoo.download("NOPE").empty
    assert yahoo.download("EEM").empty and "Too Many" in yahoo.errors["EEM"]
    assert yahoo.download("EEM").empty
    assert not yahoo.download("EEM").empty
    assert "EEM" not in yahoo.errors


def test_yahoo_anomalies_are_applied(market) -> None:  # type: ignore[no-untyped-def]
    spike = [lambda s: inject_transient_spike(s, date(2024, 3, 5), 0.2, days=2)]
    yahoo = FakeYahoo(market, anomalies={"IS3Q.DE": spike})
    clean = market.series("IS3Q.DE")
    dirty = _legacy_close(yahoo.download("IS3Q.DE"))
    assert dirty.loc["2024-03-05"] == pytest.approx(clean.loc["2024-03-05"] * 1.2)
    assert dirty.loc["2024-03-07"] == pytest.approx(clean.loc["2024-03-07"])


def test_cut_period_and_resample_helpers() -> None:
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    assert cut_period(s, "max") is s
    assert len(cut_period(s, "10d")) == 10
    assert cut_period(s, "1y").index[0] >= pd.Timestamp("2020-12-31")
    assert cut_period(s, "6mo").index[0] >= pd.Timestamp("2021-06-30")
    w = resample_like_yahoo(s, "1wk")
    assert all(d.weekday() == 0 for d in w.index)
    with pytest.raises(ValueError):
        resample_like_yahoo(s, "1h")


def test_justetf_json_rebases_to_the_synthetic_series(market) -> None:  # type: ignore[no-untyped-def]
    http = FakeHttp()
    justetf_routes(http, market, unavailable={"IE00BP3QZ601"})
    sess = http.session()
    r = sess.get(
        "https://www.justetf.com/api/etfs/IE00B4L5Y983/performance-chart",
        params={"locale": "it"},
        timeout=40,
        headers={"Referer": "x"},
    )
    assert r.status_code == 200
    j = r.json()
    idx = pd.to_datetime([p["date"] for p in j["series"]])
    rel = np.array([p["value"]["raw"] for p in j["series"]])
    indice = 1.0 + rel / 100.0
    scala = float(j["latestQuote"]["raw"]) / indice[-1]
    rebuilt = pd.Series(indice * scala, index=idx)
    expected = market.series("IE00B4L5Y983")
    np.testing.assert_allclose(rebuilt.to_numpy(), expected.to_numpy(), rtol=1e-12)
    assert list(rebuilt.index) == list(expected.index)
    assert (
        sess.get("https://www.justetf.com/api/etfs/IE00BP3QZ601/performance-chart").status_code
        == 500
    )
    assert sess.get("https://www.justetf.com/it/etf-profile.html?isin=X").status_code == 200
    assert http.get("https://example.invalid/").status_code == 404
    assert len(http.calls) == 4


def test_ecb_csv_parses_like_the_legacy(market) -> None:  # type: ignore[no-untyped-def]
    fx = market.fx_series(FX_KEY, date(1999, 1, 4), 1.15, 0.08)
    http = FakeHttp()
    ecb_route(http, fx)
    r = http.get(
        "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?format=csvdata",
        timeout=60,
        headers={"Accept": "text/csv"},
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    assert "TIME_PERIOD" in df and "OBS_VALUE" in df
    ecb_series = pd.Series(
        pd.to_numeric(df["OBS_VALUE"]).values, index=pd.to_datetime(df["TIME_PERIOD"])
    )
    assert len(ecb_series) == len(fx)
    np.testing.assert_allclose(ecb_series.to_numpy(), fx.round(4).to_numpy())
    down = FakeHttp()
    ecb_route(down, fx, available=False)
    with pytest.raises(OSError):
        down.get("https://data-api.ecb.europa.eu/service/data/EXR/x").raise_for_status()


def test_activate_patches_yfinance_and_requests(market) -> None:  # type: ignore[no-untyped-def]
    import requests
    import yfinance as yf

    yahoo = FakeYahoo(market)
    http = FakeHttp()
    justetf_routes(http, market)
    with activate(yahoo, http):
        raw = yf.download("SPY", period="1y", interval="1d", progress=False)
        assert not raw.empty
        assert yf.download("ZZZZ").empty and "ZZZZ" in yf.shared._ERRORS
        s = requests.Session()
        s.headers.update({"User-Agent": "test"})
        assert (
            s.get("https://www.justetf.com/api/etfs/IE00B5BMR087/performance-chart").status_code
            == 200
        )
        assert requests.get("https://example.invalid/").status_code == 404
    assert yf.download is not yahoo.download
