"""A long-history proxy for a fund too young to be estimated on its own prices.

A fund launched a few months ago has too little history for the volatility,
the correlations, the Monte Carlo and the historical scenarios. When the
configuration is inferred, such a fund gets a ``proxy``: an ETF with many years
of prices whose returns stand in for the fund's before its first price (see
:func:`portfolio_xray.prices.splice.extend_with_proxy`).

The proxy is chosen from the fund facts (:class:`FundFacts`):

1. its index, when it is one of :data:`BY_INDEX` (the same index, or one that
   moves almost the same way, e.g. FTSE Global All Cap for FTSE All-World);
2. else its investment focus, when it starts with one of :data:`BY_FOCUS`
   (a broad market of the same region: an approximation).

Every ticker below was checked to have monthly prices on Yahoo Finance from
2014 or earlier. The first one is a UCITS listing in EUR when there is one with
a long history; the second, tried when the first has no data, is the longest
listing (often in USD, converted to EUR like every proxy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from portfolio_xray.lookthrough.issuers.etfcompare import FundFacts

__all__ = ["BY_FOCUS", "BY_INDEX", "ProxyChoice", "inception", "proxy_for"]

Pair = tuple[str, str | None]

_WORLD: Pair = ("VWRL.AS", "VT")
_MSCI_WORLD: Pair = ("SWDA.MI", "URTH")
_SP500: Pair = ("CSSPX.MI", "SPY")
_MSCI_EM: Pair = ("EIMI.MI", "EEM")
_FTSE_EM: Pair = ("VFEM.AS", "VWO")
_MSCI_EUROPE: Pair = ("SMEA.MI", "IEUR")
_FTSE_EUROPE: Pair = ("VEUR.AS", "VGK")
_EUROPE_SMALL: Pair = ("IEUS", None)
_JAPAN: Pair = ("VJPN.AS", "EWJ")

BY_INDEX: dict[str, Pair] = {
    "FTSE ALL-WORLD": _WORLD,
    "FTSE GLOBAL ALL CAP": _WORLD,
    "MSCI ACWI": ("ACWI", "VT"),
    "MSCI ACWI IMI": ("ACWI", "VT"),
    "MSCI ALL COUNTRY WORLD": ("ACWI", "VT"),
    "MSCI WORLD": _MSCI_WORLD,
    "S&P 500": _SP500,
    "NASDAQ-100": ("QQQ", None),
    "NASDAQ 100": ("QQQ", None),
    "MSCI EMERGING MARKETS": _MSCI_EM,
    "MSCI EMERGING MARKETS IMI": _MSCI_EM,
    "MSCI EM": _MSCI_EM,
    "MSCI EM IMI": _MSCI_EM,
    "FTSE EMERGING": _FTSE_EM,
    "MSCI EUROPE": _MSCI_EUROPE,
    "FTSE DEVELOPED EUROPE": _FTSE_EUROPE,
    "STOXX EUROPE 600": ("EXSA.DE", "VGK"),
    "MSCI EMU": ("EZU", None),
    "MSCI EUROPE SMALL CAP": _EUROPE_SMALL,
    "MSCI EAFE": ("EFA", None),
    "FTSE JAPAN": _JAPAN,
    "MSCI JAPAN": ("EWJ", "VJPN.AS"),
}
"""Normalised index name (see :func:`_normalise`) to ``(proxy, fallback)``."""

BY_FOCUS: tuple[tuple[str, Pair], ...] = (
    ("EQUITY, WORLD", _WORLD),
    ("EQUITY, GLOBAL", _WORLD),
    ("EQUITY, EUROPE, SMALL CAP", _EUROPE_SMALL),
    ("EQUITY, EUROPE", _MSCI_EUROPE),
    ("EQUITY, EUROZONE", ("EZU", None)),
    ("EQUITY, EMERGING MARKETS", _MSCI_EM),
    ("EQUITY, JAPAN", _JAPAN),
    ("EQUITY, UNITED STATES", _SP500),
    ("EQUITY, USA", _SP500),
    ("EQUITY, NORTH AMERICA", _SP500),
    ("EQUITY, ASIA PACIFIC", ("VPL", None)),
)
"""Investment focus prefix to ``(proxy, fallback)``, the most specific first."""

_NOISE = re.compile(r"\b(INDEX|NET RETURN|TOTAL RETURN|NR|TR|USD|EUR)\b")
_MONTHS: tuple[str, ...] = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_DATE = re.compile(r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.I)


@dataclass(frozen=True)
class ProxyChoice:
    proxy: str
    fallback: str | None
    basis: Literal["index", "focus"]
    """``index``: the fund's own index (or an equivalent); ``focus``: only its region."""
    matched: str
    """The index or focus as the fund facts give it."""
    months: int
    """Months between the launch and the portfolio date."""


def _normalise(text: str) -> str:
    text = _NOISE.sub(" ", text.upper().replace("®", " ").replace("™", " "))
    return re.sub(r"\s+", " ", text).strip(" -")


def inception(text: str) -> date | None:
    """The launch date in the fund facts (``18 August 2026``, maybe with text after)."""
    found = _DATE.search(text)
    if found is None:
        return None
    day, month, year = found.groups()
    try:
        return date(int(year), _MONTHS.index(month.lower()) + 1, int(day))
    except ValueError:
        return None


def proxy_for(facts: FundFacts | None, as_of: date, min_months: int) -> ProxyChoice | None:
    """The proxy of a fund launched less than ``min_months`` before ``as_of``.

    ``None`` when the fund is older, its launch date is unknown, or neither its
    index nor its focus is in the tables.
    """
    if facts is None:
        return None
    launched = inception(facts.inception_date)
    if launched is None:
        return None
    months = (as_of.year - launched.year) * 12 + as_of.month - launched.month
    if months >= min_months:
        return None
    pair = BY_INDEX.get(_normalise(facts.index))
    if pair is not None:
        return ProxyChoice(pair[0], pair[1], "index", facts.index, months)
    focus = _normalise(facts.focus)
    for prefix, pair in BY_FOCUS:
        if focus == prefix or focus.startswith(prefix + ","):
            return ProxyChoice(pair[0], pair[1], "focus", facts.focus, months)
    return None
