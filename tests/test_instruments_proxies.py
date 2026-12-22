"""The long-history proxy of a young fund, from its fund facts."""

from __future__ import annotations

from datetime import date

import pytest

from portfolio_xray.instruments.proxies import BY_FOCUS, BY_INDEX, inception, proxy_for
from portfolio_xray.lookthrough.issuers.etfcompare import FundFacts

AS_OF = date(2026, 10, 16)


def young(index: str, focus: str = "") -> FundFacts:
    return FundFacts("n", focus, index, "18 August 2026")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("18 August 2026", date(2026, 8, 18)),
        ("25 May 2007 This financial instrument may not be eligible", date(2007, 5, 25)),
        ("4 march 2025", date(2025, 3, 4)),
        ("31 February 2025", None),
        ("", None),
        ("2025-03-04", None),
    ],
)
def test_the_launch_date_is_read_from_the_facts(text: str, expected: date | None) -> None:
    assert inception(text) == expected


@pytest.mark.parametrize(
    ("index", "proxy"),
    [
        ("FTSE Global All Cap", "VWRL.AS"),
        ("FTSE All-World Index", "VWRL.AS"),
        ("MSCI World Net Return EUR", "SWDA.MI"),
        ("S&P 500®", "CSSPX.MI"),
        ("msci emerging markets imi", "EIMI.MI"),
    ],
)
def test_the_index_picks_the_proxy(index: str, proxy: str) -> None:
    choice = proxy_for(young(index), AS_OF, 24)
    assert choice is not None
    assert (choice.proxy, choice.basis, choice.matched, choice.months) == (proxy, "index", index, 2)


def test_without_a_known_index_the_focus_picks_it_the_most_specific_first() -> None:
    small = proxy_for(young("Some Index", "Equity, Europe, Small Cap"), AS_OF, 24)
    europe = proxy_for(young("Some Index", "Equity, Europe, Industrials"), AS_OF, 24)
    assert small is not None and (small.proxy, small.basis) == ("IEUS", "focus")
    assert europe is not None and europe.proxy == "SMEA.MI"
    assert proxy_for(young("Some Index", "Equity, Europeans"), AS_OF, 24) is None


def test_an_older_fund_or_an_unknown_one_gets_none() -> None:
    old = FundFacts("n", "Equity, World", "FTSE All-World", "16 October 2024")
    assert proxy_for(old, AS_OF, 24) is None  # exactly 24 months
    assert proxy_for(FundFacts("n", "Equity, World", "FTSE All-World", ""), AS_OF, 24) is None
    assert proxy_for(young("Gold", "Commodities, Precious Metals"), AS_OF, 24) is None
    assert proxy_for(None, AS_OF, 24) is None


def test_every_proxy_is_a_ticker_and_not_a_fallback_of_itself() -> None:
    pairs = list(BY_INDEX.values()) + [pair for _, pair in BY_FOCUS]
    for proxy, fallback in pairs:
        assert proxy and proxy.strip() == proxy
        assert fallback != proxy
