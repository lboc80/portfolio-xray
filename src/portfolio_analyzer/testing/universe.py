"""The synthetic universe behind ``examples/example_portfolio.csv``.

Registers a synthetic series for every identifier the example configuration
can ask for: the eight ETFs (by ISIN, as justETF serves them, and by exchange
ticker, as Yahoo serves them), their long-history proxies and fallbacks, the
market and factor proxies, the bootstrap market proxies and the EUR/USD rate.
Start dates mimic the real launch dates so that coverage rules (which proxy
covers the 2008 window, which ETF is "young") are exercised.
"""

from __future__ import annotations

from datetime import date

from portfolio_analyzer.testing.synthetic import (
    EUR_HOLIDAYS,
    USD_HOLIDAYS,
    SeriesSpec,
    SyntheticMarket,
)

__all__ = ["AS_OF", "ETF_TICKER_BY_ISIN", "FX_KEY", "example_market"]

#: Frozen "today" of the fixture: the extraction date of the example CSV.
AS_OF = date(2025, 6, 30)

FX_KEY = "EURUSD=X"

#: ISIN -> Yahoo ticker of the example ETFs (mirrors the example config).
ETF_TICKER_BY_ISIN: dict[str, str] = {
    "IE00B4L5Y983": "EUNL.DE",
    "IE00B5BMR087": "SXR8.DE",
    "IE00BKM4GZ66": "IS3N.DE",
    "LU0274209237": "XMEU.DE",
    "IE00BF4RFH31": "IUSN.DE",
    "IE00B3WJKG14": "QDVE.DE",
    "LU0290358497": "XEON.DE",
    "IE00BP3QZ601": "IS3Q.DE",
}

#: Yahoo tickers quoting the same instrument on another exchange.
ETF_ALTERNATIVES: dict[str, str] = {"SWDA.MI": "EUNL.DE"}

# (isin, start, drift, vol, beta, terminal price)
# The terminal price is the last close: it matches the price in the example
# CSV so the mark-to-market uses market prices, except the sector ETF whose
# market price is deliberately 20 % off (the "use the CSV price" fallback).
_ETFS: tuple[tuple[str, date, float, float, float, float], ...] = (
    ("IE00B4L5Y983", date(2009, 9, 25), 0.08, 0.15, 1.00, 98.42),
    ("IE00B5BMR087", date(2010, 5, 19), 0.10, 0.17, 1.05, 545.10),
    ("IE00BKM4GZ66", date(2014, 5, 30), 0.05, 0.19, 1.10, 33.85),
    ("LU0274209237", date(2007, 1, 4), 0.06, 0.16, 0.95, 78.90),
    ("IE00BF4RFH31", date(2018, 3, 27), 0.07, 0.19, 1.15, 7.12),
    ("IE00B3WJKG14", date(2015, 11, 20), 0.14, 0.24, 1.30, 35.52),
    ("LU0290358497", date(2007, 6, 26), 0.015, 0.002, 0.00, 143.25),
    ("IE00BP3QZ601", date(2014, 10, 6), 0.09, 0.15, 0.90, 62.40),
)

# (ticker, start, drift, vol, beta, initial price) — USD-quoted US ETFs.
_PROXIES: tuple[tuple[str, date, float, float, float, float], ...] = (
    ("URTH", date(2012, 1, 12), 0.08, 0.15, 1.00, 60.0),
    ("ACWI", date(2008, 3, 28), 0.08, 0.15, 1.00, 50.0),
    ("IOO", date(2000, 12, 8), 0.07, 0.15, 1.00, 60.0),
    ("SPY", date(2000, 1, 3), 0.10, 0.17, 1.05, 140.0),
    ("EEM", date(2003, 4, 14), 0.06, 0.20, 1.10, 15.0),
    ("IEUR", date(2014, 6, 12), 0.06, 0.16, 0.95, 45.0),
    ("VGK", date(2005, 3, 10), 0.06, 0.17, 0.95, 50.0),
    ("SCZ", date(2007, 12, 12), 0.07, 0.19, 1.15, 50.0),
    ("IWM", date(2000, 5, 26), 0.08, 0.20, 1.15, 50.0),
    ("XLK", date(2000, 1, 3), 0.12, 0.24, 1.30, 50.0),
    ("QQQ", date(1999, 3, 10), 0.13, 0.26, 1.25, 100.0),
    ("QUAL", date(2013, 7, 18), 0.09, 0.15, 0.90, 50.0),
    ("VLUE", date(2013, 4, 18), 0.07, 0.17, 1.05, 50.0),
    ("MGK", date(2007, 12, 21), 0.12, 0.20, 1.15, 40.0),
    ("MTUM", date(2013, 4, 18), 0.10, 0.17, 1.00, 50.0),
    ("USMV", date(2011, 10, 20), 0.08, 0.12, 0.70, 30.0),
    ("IWDA.L", date(2009, 9, 25), 0.08, 0.15, 1.00, 20.0),
)


def example_market(end: date = AS_OF) -> SyntheticMarket:
    """Build the synthetic market of the example universe ending on ``end``."""
    market = SyntheticMarket(end=end)
    for isin, start, drift, vol, beta, last in _ETFS:
        market.register(
            SeriesSpec(
                key=isin,
                start=start,
                annual_drift=drift,
                annual_vol=vol,
                market_beta=beta,
                initial_price=100.0,
                currency="EUR",
                holidays=EUR_HOLIDAYS,
                terminal_price=last,
            )
        )
        market.register_alias(ETF_TICKER_BY_ISIN[isin], isin)
    for alt, ticker in ETF_ALTERNATIVES.items():
        market.register_alias(alt, _isin_of(ticker))
    for ticker, start, drift, vol, beta, p0 in _PROXIES:
        market.register(
            SeriesSpec(
                key=ticker,
                start=start,
                annual_drift=drift,
                annual_vol=vol,
                market_beta=beta,
                initial_price=p0,
                currency="USD",
                holidays=USD_HOLIDAYS,
            )
        )
    return market


def _isin_of(ticker: str) -> str:
    return next(i for i, t in ETF_TICKER_BY_ISIN.items() if t == ticker)
