"""Currency conversion to EUR (legacy ``cambio_eurusd``, ``valuta_ticker``,
``_AVVISO_FX`` / ``serie_in_eur``).

The legacy converts USD-quoted proxies by dividing the price by the EUR/USD
rate (USD per EUR); other foreign currencies are left as they are with a
one-off note. The rate comes from the ECB when that source is configured and
available, otherwise from the Yahoo ``EURUSD=X`` series.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics, Severity
from portfolio_analyzer.instruments.exchanges import suffix_currency
from portfolio_analyzer.prices.base import Interval, PriceProvider, PriceSeries
from portfolio_analyzer.prices.ecb import EURUSD, EcbFxProvider

__all__ = ["YAHOO_EURUSD", "eurusd", "quote_currency", "to_eur"]

YAHOO_EURUSD = "EURUSD=X"


def eurusd(
    interval: Interval,
    ecb: EcbFxProvider | None,
    yahoo: PriceProvider | None,
    diagnostics: Diagnostics | None = None,
) -> pd.Series | None:
    """EUR/USD rate (USD per EUR) over the full history at ``interval``.

    The ECB source is used when configured (``ecb`` not ``None``) and
    available; otherwise Yahoo ``EURUSD=X``. ``None`` when neither answers.
    """
    fetched: PriceSeries | None = None
    if ecb is not None:
        fetched = ecb.fetch(EURUSD, "max", interval)
        if fetched is None and diagnostics is not None:
            diagnostics.info(
                "fx_fallback_yahoo", f"ECB EUR/USD rate unavailable: using Yahoo {YAHOO_EURUSD}"
            )
    if fetched is None and yahoo is not None:
        fetched = yahoo.fetch(YAHOO_EURUSD, "max", interval)
    return None if fetched is None else fetched.series


def quote_currency(ticker: str, overrides: Mapping[str, str] | None = None) -> str:
    """Quote currency of a Yahoo ticker: the configured override first, then
    the exchange-suffix table (no suffix → USD, unknown suffix → EUR)."""
    if overrides and ticker in overrides:
        return overrides[ticker]
    return suffix_currency(ticker)


def to_eur(
    series: pd.Series | None,
    ticker: str,
    fx: pd.Series | None,
    currency_overrides: Mapping[str, str] | None = None,
    diagnostics: Diagnostics | None = None,
    enabled: bool = True,
    seen: set[str] | None = None,
) -> pd.Series | None:
    """Convert a USD-quoted series to EUR (``price / EURUSD``).

    EUR series and empty inputs are returned unchanged, as is everything when
    ``enabled`` is false. A currency other than USD is left as is with an
    ``fx_unsupported_currency`` note; a USD series without a rate is left as
    is with an ``fx_missing`` warning. Both are recorded once per ``seen`` set
    (the caller keeps one per run, like the legacy ``_AVVISO_FX`` global);
    without ``seen`` every call records its note.
    """
    if series is None or len(series) == 0 or not enabled:
        return series
    currency = quote_currency(ticker, currency_overrides)
    if currency == "EUR":
        return series
    if currency != "USD":
        _note_once(
            diagnostics,
            seen,
            currency,
            "info",
            "fx_unsupported_currency",
            f"{currency}->EUR conversion not handled: {ticker} stays in {currency}",
            ticker=ticker,
            currency=currency,
        )
        return series
    if fx is None or len(fx) == 0:
        _note_once(
            diagnostics,
            seen,
            "USD",
            "warning",
            "fx_missing",
            "EUR/USD rate unavailable: US proxies stay in USD",
            ticker=ticker,
            currency="USD",
        )
        return series
    idx = pd.to_datetime(series.index)
    rate = fx.copy()
    rate.index = pd.to_datetime(rate.index)
    rate = rate[~rate.index.duplicated()].sort_index()
    aligned = rate.reindex(rate.index.union(idx)).ffill().bfill().reindex(idx)
    out = pd.Series(
        series.to_numpy() / aligned.to_numpy(),
        index=series.index,
        name=getattr(series, "name", None),
    )
    return out.dropna()


def _note_once(
    diagnostics: Diagnostics | None,
    seen: set[str] | None,
    key: str,
    severity: Severity,
    code: str,
    message: str,
    **context: str,
) -> None:
    if seen is not None:
        if key in seen:
            return
        seen.add(key)
    if diagnostics is not None:
        diagnostics.add(code, message, severity, **context)
