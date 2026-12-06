"""Exchange conventions: OpenFIGI exchange codes, Yahoo suffixes, quote
currencies and alternative listings.

Tables here describe markets, not the user's portfolio; per-instrument
overrides come from the configuration.
"""

from __future__ import annotations

__all__ = [
    "EXCHANGE_CODE_TO_SUFFIX",
    "SUFFIX_CURRENCY",
    "alternatives",
    "exchange_suffix",
    "suffix_currency",
    "suffix_of",
]

#: OpenFIGI ``exchCode`` → Yahoo Finance ticker suffix.
EXCHANGE_CODE_TO_SUFFIX: dict[str, str] = {
    "IM": ".MI",  # Borsa Italiana
    "GY": ".DE",  # Xetra
    "GR": ".DE",  # Xetra (alternative code)
    "LN": ".L",  # London Stock Exchange
    "NA": ".AS",  # Euronext Amsterdam
    "FP": ".PA",  # Euronext Paris
    "SW": ".SW",  # SIX Swiss Exchange
    "SE": ".SW",
    "US": "",  # US consolidated
    "UN": "",  # NYSE
    "UW": "",  # Nasdaq
    "UP": "",  # NYSE Arca
}

#: Yahoo suffix → quote currency (legacy ``valuta_ticker`` table; no suffix = USD).
SUFFIX_CURRENCY: dict[str, str] = {
    "": "USD",
    "MI": "EUR",
    "DE": "EUR",
    "PA": "EUR",
    "AS": "EUR",
    "F": "EUR",
    "L": "USD",
    "SW": "CHF",
}

#: Exchanges whose tickers are retried on Xetra with the same symbol
#: (legacy ``_alternative_yahoo``: ``X.MI`` → ``X.DE``).
_SAME_SYMBOL_FALLBACK: dict[str, str] = {".MI": ".DE"}


def suffix_of(ticker: str) -> str:
    """``"EUNL.DE"`` → ``"DE"``; ``"SPY"`` → ``""``."""
    return ticker.rsplit(".", 1)[1].upper() if "." in ticker else ""


def suffix_currency(ticker: str) -> str:
    """Quote currency from the ticker suffix (unknown European suffix → EUR)."""
    return SUFFIX_CURRENCY.get(suffix_of(ticker), "EUR")


def exchange_suffix(exchange_code: str) -> str | None:
    """Yahoo suffix for an OpenFIGI exchange code, ``None`` if unknown."""
    return EXCHANGE_CODE_TO_SUFFIX.get(exchange_code.upper())


def alternatives(ticker: str, configured: list[str] | None = None) -> list[str]:
    """Alternative Yahoo symbols to try when ``ticker`` has no data: the
    configured ones first, then the same symbol on the fallback exchange."""
    alt = list(configured or [])
    for src, dst in _SAME_SYMBOL_FALLBACK.items():
        if ticker.endswith(src):
            candidate = ticker[: -len(src)] + dst
            if candidate not in alt:
                alt.append(candidate)
    return alt
