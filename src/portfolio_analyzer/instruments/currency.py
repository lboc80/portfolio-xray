"""Quote currency of a price ticker.

The legacy ``valuta_ticker`` derived the currency from the Yahoo exchange
suffix and let ``VALUTA_PROXY`` override single tickers. The port keeps the
suffix table in :mod:`portfolio_analyzer.instruments.exchanges` and takes the
overrides from ``sources.ticker_currency_overrides`` in the configuration.
"""

from __future__ import annotations

from collections.abc import Mapping

from portfolio_analyzer.instruments import exchanges

__all__ = ["quote_currency"]


def quote_currency(ticker: str, overrides: Mapping[str, str] | None = None) -> str:
    """Currency in which ``ticker`` is quoted.

    An override for the exact ticker wins; otherwise the exchange suffix
    decides (no suffix and ``.L`` → USD, ``.MI``/``.DE``/``.PA``/``.AS``/``.F``
    → EUR, ``.SW`` → CHF, unknown suffix → EUR).
    """
    if overrides and ticker in overrides:
        return overrides[ticker]
    return exchanges.suffix_currency(ticker)
