from __future__ import annotations

import pandas as pd
import pytest

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import PriceProvider
from portfolio_analyzer.prices.yahoo import YahooProvider, extract_close, yfinance_error
from portfolio_analyzer.testing.fakes import FakeYahoo, activate
from portfolio_analyzer.testing.synthetic import SyntheticMarket
from portfolio_analyzer.testing.universe import AS_OF, example_market


@pytest.fixture(scope="module")
def market() -> SyntheticMarket:
    return example_market()


def _provider(
    attempts: int = 3, alternatives: dict[str, list[str]] | None = None
) -> tuple[YahooProvider, list[float]]:
    """A provider with an injected sleep recorder instead of ``time.sleep``."""
    sleeps: list[float] = []
    provider = YahooProvider(
        Diagnostics(), attempts=attempts, sleep=sleeps.append, alternatives=alternatives
    )
    return provider, sleeps


def test_is_a_price_provider() -> None:
    provider, _ = _provider()
    assert isinstance(provider, PriceProvider)
    assert provider.name == "yahoo"


def test_multiindex_extraction_matches_the_market(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market)
    provider, sleeps = _provider()
    with activate(yahoo, None):
        ps = provider.fetch("SPY", period="max", interval="1d")
    assert ps is not None
    pd.testing.assert_series_equal(ps.series, market.series("SPY"), check_names=False)
    assert ps.symbol == "SPY" and ps.source == "yahoo"
    assert ps.resolved_symbol is None and ps.currency == "USD"
    assert ps.label == "Yahoo (SPY)"
    assert yahoo.calls == [("SPY", "max", "1d")]
    assert sleeps == [] and provider.diagnostics == []


def test_period_and_interval_are_passed_through(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market)
    provider, _ = _provider()
    with activate(yahoo, None):
        weekly = provider.fetch("SPY", period="5y", interval="1wk")
        monthly = provider.fetch("EUNL.DE", period="max", interval="1mo")
    assert yahoo.calls == [("SPY", "5y", "1wk"), ("EUNL.DE", "max", "1mo")]
    assert weekly is not None and monthly is not None
    assert all(d.weekday() == 0 for d in weekly.series.index)
    assert weekly.series.index[0] >= pd.Timestamp(AS_OF) - pd.DateOffset(years=5, days=7)
    assert all(d.day == 1 for d in monthly.series.index)
    assert monthly.currency == "EUR"


def test_extract_close_flat_and_multiindex() -> None:
    idx = pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-03"])
    flat = pd.DataFrame({"Close": [1.0, float("nan"), 3.0], "Adj Close": [2.0, 4.0, 6.0]}, idx)
    assert list(extract_close(flat)) == [2.0, 4.0, 6.0]
    assert list(extract_close(flat[["Close"]])) == [1.0, 3.0]
    cols = pd.MultiIndex.from_tuples([("Close", "A"), ("Close", "B")])
    multi = pd.DataFrame([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], index=idx, columns=cols)
    assert list(extract_close(multi)) == [1.0, 2.0, 3.0]


def test_delisted_symbol_is_not_retried(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, unavailable={"SPY"})
    provider, sleeps = _provider()
    with activate(yahoo, None):
        assert provider.fetch("SPY") is None
    assert yahoo.calls == [("SPY", "max", "1d")]
    assert sleeps == []
    # "possibly delisted" is not worth a warning, and SPY has no alternatives.
    assert provider.diagnostics == []


def test_flaky_symbol_is_retried_with_backoff(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, flaky={"EEM": 2})
    provider, sleeps = _provider()
    with activate(yahoo, None):
        ps = provider.fetch("EEM")
    assert ps is not None
    pd.testing.assert_series_equal(ps.series, market.series("EEM"), check_names=False)
    assert yahoo.calls == [("EEM", "max", "1d")] * 3
    assert sleeps == [2, 5]
    assert provider.diagnostics == []


def test_persistent_rate_limit_warns_after_all_attempts(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, flaky={"EEM": 5})
    provider, sleeps = _provider()
    with activate(yahoo, None):
        assert provider.fetch("EEM") is None
    assert len(yahoo.calls) == 3 and sleeps == [2, 5]
    assert provider.diagnostics.codes() == ["yahoo_no_data"]
    d = provider.diagnostics[0]
    assert d.severity == "warning"
    assert d.message.startswith("Yahoo EEM (max/1d): Too Many Requests")
    assert d.context["symbol"] == "EEM" and len(d.context["error"]) <= 80


def test_attempts_parameter_controls_the_ladder(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, flaky={"EEM": 5})
    provider, sleeps = _provider(attempts=4)
    with activate(yahoo, None):
        assert provider.fetch("EEM") is None
    assert len(yahoo.calls) == 4 and sleeps == [2, 5, 10]


def test_not_found_stops_retrying_but_still_warns(market: SyntheticMarket) -> None:
    """Legacy quirk: ``not found`` short-circuits the retry ladder but is not
    in the list of silent errors, so the warning is still emitted."""
    yahoo = FakeYahoo(market)
    provider, sleeps = _provider()

    def download(tickers: str, **_: object) -> pd.DataFrame:
        yahoo.calls.append((tickers, None, "1d"))
        yahoo.errors[tickers] = "Symbol not found on Yahoo"
        return pd.DataFrame()

    yahoo.download = download  # type: ignore[method-assign]
    with activate(yahoo, None):
        assert provider.fetch("SPY") is None
    assert len(yahoo.calls) == 1 and sleeps == []
    assert provider.diagnostics.codes() == ["yahoo_no_data"]


def test_exception_counts_as_failed_attempt(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market)
    provider, sleeps = _provider()
    calls: list[str] = []

    def download(tickers: str, **_: object) -> pd.DataFrame:
        calls.append(tickers)
        raise RuntimeError("connection reset by peer " + "x" * 100)

    yahoo.download = download  # type: ignore[method-assign]
    with activate(yahoo, None):
        assert provider.fetch("SPY") is None
    assert calls == ["SPY"] * 3 and sleeps == [2, 5]
    assert provider.diagnostics.codes() == ["yahoo_no_data"]
    assert len(provider.diagnostics[0].context["error"]) == 80


def test_all_nan_frame_is_a_failed_attempt(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market)
    provider, sleeps = _provider(attempts=2)
    idx = pd.DatetimeIndex(["2025-01-01"])

    def download(tickers: str, **_: object) -> pd.DataFrame:
        yahoo.calls.append((tickers, None, "1d"))
        return pd.DataFrame({"Close": [float("nan")]}, index=idx)

    yahoo.download = download  # type: ignore[method-assign]
    with activate(yahoo, None):
        assert provider.fetch("SPY") is None
    assert len(yahoo.calls) == 2 and sleeps == [2]
    assert provider.diagnostics == []  # no error text recorded → nothing to warn about


def test_alternative_listing_is_used_and_remembered(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, unavailable={"EUNL.DE"})
    provider, sleeps = _provider(alternatives={"EUNL.DE": ["SWDA.MI"]})
    with activate(yahoo, None):
        ps = provider.fetch("EUNL.DE", period="max", interval="1d")
    assert ps is not None
    pd.testing.assert_series_equal(ps.series, market.series("EUNL.DE"), check_names=False)
    assert ps.symbol == "EUNL.DE" and ps.resolved_symbol == "SWDA.MI"
    assert ps.currency == "EUR" and ps.label == "Yahoo (SWDA.MI)"
    assert yahoo.calls == [("EUNL.DE", "max", "1d"), ("SWDA.MI", "max", "1d")]
    assert sleeps == []
    assert provider.diagnostics.codes() == ["yahoo_alternative_used"]
    assert provider.diagnostics[0].severity == "info"
    assert provider.diagnostics[0].context == {"symbol": "EUNL.DE", "alternative": "SWDA.MI"}
    assert provider.symbol_used == {"EUNL.DE": "SWDA.MI"}

    # A second fetch goes straight to the alternative, silently.
    with activate(yahoo, None):
        again = provider.fetch("EUNL.DE", period="1y", interval="1wk")
    assert yahoo.calls[2:] == [("SWDA.MI", "1y", "1wk")]
    assert again is not None and again.resolved_symbol == "SWDA.MI"
    assert provider.diagnostics.codes() == ["yahoo_alternative_used"]


def test_remembered_alternative_that_fails_is_not_replaced(market: SyntheticMarket) -> None:
    """Legacy: alternatives are only tried when the primary symbol itself
    was requested; a failing remembered alternative is reported and kept."""
    yahoo = FakeYahoo(market, unavailable={"EUNL.DE"}, flaky={"SWDA.MI": 5})
    provider, sleeps = _provider(alternatives={"EUNL.DE": ["SWDA.MI", "IWDA.L"]})
    provider.symbol_used["EUNL.DE"] = "SWDA.MI"
    with activate(yahoo, None):
        assert provider.fetch("EUNL.DE") is None
    assert yahoo.calls == [("SWDA.MI", "max", "1d")] * 3
    assert sleeps == [2, 5]
    assert provider.diagnostics.codes() == ["yahoo_no_data"]
    assert provider.diagnostics[0].context["symbol"] == "SWDA.MI"
    assert provider.symbol_used == {"EUNL.DE": "SWDA.MI"}


def test_primary_warning_is_kept_when_alternative_succeeds(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, flaky={"EUNL.DE": 5})
    provider, sleeps = _provider(alternatives={"EUNL.DE": ["SWDA.MI"]})
    with activate(yahoo, None):
        ps = provider.fetch("EUNL.DE")
    assert ps is not None and ps.resolved_symbol == "SWDA.MI"
    assert sleeps == [2, 5]
    assert provider.diagnostics.codes() == ["yahoo_no_data", "yahoo_alternative_used"]


def test_alternatives_all_failing(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, unavailable={"SXR8.MI", "SXR8.DE", "NOPE.L"})
    provider, sleeps = _provider(alternatives={"SXR8.MI": ["NOPE.L"]})
    with activate(yahoo, None):
        assert provider.fetch("SXR8.MI") is None
    # Configured alternative first, then the same symbol on Xetra.
    assert yahoo.calls == [
        ("SXR8.MI", "max", "1d"),
        ("NOPE.L", "max", "1d"),
        ("SXR8.DE", "max", "1d"),
    ]
    assert sleeps == []
    assert provider.diagnostics.codes() == ["yahoo_no_alternative"]
    d = provider.diagnostics[0]
    assert d.severity == "warning"
    assert d.context == {"symbol": "SXR8.MI", "alternatives": ["NOPE.L", "SXR8.DE"]}
    assert "NOPE.L, SXR8.DE" in d.message
    assert provider.symbol_used == {}


def test_alternatives_are_tried_silently(market: SyntheticMarket) -> None:
    """Rate-limit errors on the alternatives do not produce ``yahoo_no_data``."""
    yahoo = FakeYahoo(market, unavailable={"XMEU.MI"}, flaky={"XMEU.DE": 5})
    provider, sleeps = _provider()
    with activate(yahoo, None):
        assert provider.fetch("XMEU.MI") is None
    assert yahoo.calls[0] == ("XMEU.MI", "max", "1d")
    assert yahoo.calls[1:] == [("XMEU.DE", "max", "1d")] * 3
    assert sleeps == [2, 5]
    assert provider.diagnostics.codes() == ["yahoo_no_alternative"]


def test_no_alternatives_no_warning_for_delisted(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, unavailable={"IWM"}, flaky={"XLK": 5})
    provider, _ = _provider()
    with activate(yahoo, None):
        assert provider.fetch("IWM") is None
        assert provider.fetch("XLK") is None
    codes = provider.diagnostics.codes()
    assert "yahoo_no_alternative" not in codes
    assert codes == ["yahoo_no_data"]
    assert provider.diagnostics[0].context["symbol"] == "XLK"


def test_default_diagnostics_and_yfinance_error(market: SyntheticMarket) -> None:
    yahoo = FakeYahoo(market, unavailable={"SPY"})
    provider = YahooProvider(sleep=lambda _: None)
    assert isinstance(provider.diagnostics, Diagnostics) and provider.attempts == 3
    with activate(yahoo, None):
        assert yfinance_error("SPY") == ""
        yahoo.download("SPY")
        err = yfinance_error("SPY")
        assert err.startswith("SPY: possibly delisted") and len(err) <= 80
