from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.testing.synthetic import (
    SeriesSpec,
    SyntheticMarket,
    inject_level_shift,
    inject_transient_spike,
)
from portfolio_analyzer.testing.universe import AS_OF, ETF_TICKER_BY_ISIN, example_market


def test_series_are_deterministic_and_order_independent() -> None:
    a = SyntheticMarket(end=date(2020, 12, 31))
    a.register(SeriesSpec("X", date(2015, 1, 1)))
    a.register(SeriesSpec("Y", date(2016, 1, 1)))
    b = SyntheticMarket(end=date(2020, 12, 31))
    b.register(SeriesSpec("Y", date(2016, 1, 1)))
    b.register(SeriesSpec("X", date(2015, 1, 1)))
    _ = b.series("Y")
    pd.testing.assert_series_equal(a.series("X"), b.series("X"))
    pd.testing.assert_series_equal(a.series("Y"), b.series("Y"))


def test_series_respect_start_end_and_holidays() -> None:
    m = SyntheticMarket(end=date(2021, 1, 15))
    m.register(SeriesSpec("H", date(2020, 12, 1), holidays=("12-24", "12-31")))
    s = m.series("H")
    assert s.index[0] == pd.Timestamp("2020-12-01")
    assert s.index[-1] == pd.Timestamp("2021-01-15")
    assert pd.Timestamp("2020-12-24") not in s.index
    assert pd.Timestamp("2020-12-31") not in s.index
    assert (s > 0).all()
    assert s.iloc[0] == 100.0


def test_market_regimes_produce_crisis_drawdowns() -> None:
    m = example_market()
    spy = m.series("SPY")
    crisis = spy[(spy.index >= "2007-10-09") & (spy.index <= "2009-03-09")]
    assert crisis.iloc[-1] / crisis.iloc[0] - 1 < -0.30
    covid = spy[(spy.index >= "2020-02-19") & (spy.index <= "2020-03-23")]
    assert covid.iloc[-1] / covid.iloc[0] - 1 < -0.15
    bear = spy[(spy.index >= "2022-01-03") & (spy.index <= "2022-10-12")]
    assert bear.iloc[-1] / bear.iloc[0] - 1 < -0.10


def test_example_universe_covers_every_identifier() -> None:
    m = example_market()
    for isin, ticker in ETF_TICKER_BY_ISIN.items():
        by_isin = m.series(isin)
        by_ticker = m.series(ticker)
        assert by_ticker.name == ticker
        np.testing.assert_array_equal(by_isin.to_numpy(), by_ticker.to_numpy())
        assert by_isin.index[-1] == pd.Timestamp(AS_OF)
    for key in (
        "URTH",
        "ACWI",
        "IOO",
        "SPY",
        "EEM",
        "IEUR",
        "VGK",
        "SCZ",
        "IWM",
        "XLK",
        "QUAL",
        "VLUE",
        "MGK",
        "MTUM",
        "USMV",
        "IWDA.L",
        "SWDA.MI",
    ):
        assert m.has(key), key
    # ACWI starts after the 2008 peak, IOO covers it: the fallback path is live.
    assert m.series("ACWI").index[0] > pd.Timestamp("2007-10-09")
    assert m.series("IOO").index[0] < pd.Timestamp("2007-10-09")
    fx = m.fx_series("EURUSD=X", date(1999, 1, 4), 1.15, 0.08)
    assert fx.index[0] == pd.Timestamp("1999-01-04")
    assert fx.min() > 0.8 and fx.max() < 1.7


def test_cash_like_series_is_almost_flat() -> None:
    m = example_market()
    xeon = m.series("XEON.DE")
    r = xeon.pct_change().dropna()
    assert r.std() * np.sqrt(252) < 0.005


def test_anomaly_helpers() -> None:
    idx = pd.bdate_range("2024-01-01", "2024-01-31")
    s = pd.Series(100.0, index=idx)
    spiked = inject_transient_spike(s, date(2024, 1, 10), 0.15, days=2)
    assert spiked.loc["2024-01-10"] == pytest.approx(115.0)
    assert spiked.loc["2024-01-11"] == pytest.approx(115.0)
    assert spiked.loc["2024-01-12"] == 100.0
    shifted = inject_level_shift(s, date(2024, 1, 2), date(2024, 1, 5), 0.85)
    assert shifted.loc["2024-01-03"] == pytest.approx(85.0)
    assert shifted.loc["2024-01-08"] == 100.0
    assert s.eq(100.0).all()
