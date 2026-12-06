from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.instruments.exchanges import (
    alternatives,
    exchange_suffix,
    suffix_currency,
    suffix_of,
)
from portfolio_analyzer.prices.base import PriceSeries
from portfolio_analyzer.prices.resample import cut_and_resample, cut_period, resample


def test_price_series_label() -> None:
    s = pd.Series([1.0], index=pd.DatetimeIndex(["2025-06-30"]))
    assert PriceSeries(s, "EUNL.DE", "yahoo", "SWDA.MI").label == "Yahoo (SWDA.MI)"
    assert PriceSeries(s, "X", "yahoo").label == "Yahoo (X)"
    assert PriceSeries(s, "IE00B4L5Y983", "justetf").label == "justETF"
    assert PriceSeries(s, "EURUSD", "ecb").label == "ECB" and len(PriceSeries(s, "x", "y")) == 1
    assert isinstance(Diagnostics(), list)


def test_cut_and_resample_like_the_legacy() -> None:
    idx = pd.bdate_range("2015-01-01", "2025-06-30")
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    assert cut_period(s, "max") is s and cut_period(s, None) is s
    assert cut_period(s, "5d").index[0] >= pd.Timestamp("2025-06-22")
    assert cut_period(s, "6m").index[0] >= pd.Timestamp("2024-12-30")
    assert cut_period(s, "10y").index[0] >= pd.Timestamp("2015-06-30")
    assert cut_period(s, "weird") is s
    w = resample(s, "1wk")
    assert all(d.weekday() == 0 for d in w.index)
    assert w.iloc[-1] == s.iloc[-1]
    m = resample(s, "1mo")
    assert all(d.day == 1 for d in m.index) and m.iloc[-1] == s.iloc[-1]
    assert resample(s, "1d") is s
    assert cut_and_resample(None, "max", "1d") is None
    assert cut_and_resample(s.iloc[:0], "max", "1d") is None
    out = cut_and_resample(s, "1y", "1mo")
    assert out is not None and len(out) in (12, 13)


def test_exchange_tables() -> None:
    assert suffix_of("EUNL.DE") == "DE" and suffix_of("SPY") == ""
    assert suffix_currency("EUNL.DE") == "EUR" and suffix_currency("SPY") == "USD"
    assert suffix_currency("IWVL.L") == "USD" and suffix_currency("X.SW") == "CHF"
    assert suffix_currency("X.XX") == "EUR"
    assert exchange_suffix("IM") == ".MI" and exchange_suffix("gy") == ".DE"
    assert exchange_suffix("UW") == "" and exchange_suffix("ZZ") is None
    assert alternatives("IUSN.MI", ["XMEU.DE"]) == ["XMEU.DE", "IUSN.DE"]
    assert alternatives("IUSN.MI", ["IUSN.DE"]) == ["IUSN.DE"]
    assert alternatives("EUNL.DE", ["SWDA.MI"]) == ["SWDA.MI"]
    assert alternatives("SPY") == []
