"""Yahoo Finance price source (``yfinance``) with retry and alternative
listings.

Ports the legacy ``_errore_yf`` / ``_scarica_serie_singola_raw`` (download
with a growing pause between attempts, immediate stop when Yahoo says the
symbol has no data) and the Yahoo branch of ``scarica_serie_singola``
(alternative listings tried when the primary symbol is empty, and the
alternative remembered for later calls). ``yfinance.download`` is looked up
on the module at call time so the test fakes can patch it.

Spike cleaning and caching are not done here: the panel layer applies them.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from typing import cast

import pandas as pd
import yfinance as yf
import yfinance.shared as yf_shared

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.instruments.exchanges import alternatives, suffix_currency
from portfolio_analyzer.prices.base import Interval, Period, PriceSeries

__all__ = ["YahooProvider", "extract_close", "yfinance_error"]

#: Pause (seconds) before attempt ``k + 1`` after a failed attempt ``k``.
RETRY_PAUSES: tuple[float, ...] = (2, 5, 10)

#: Errors for which retrying is pointless (legacy: stop the ladder at once).
_NO_RETRY_RE = re.compile(r"delisted|no data found|no price data|not found", re.I)
#: Errors that are not worth a warning (legacy: ``[!]`` is printed for the
#: others). Note that ``not found`` stops the retries but is still reported.
_SILENT_RE = re.compile(r"delisted|no data found|no price data", re.I)


def yfinance_error(ticker: str) -> str:
    """The error text yfinance records for ``ticker`` without raising it
    (legacy ``_errore_yf``), cut to 80 characters; ``""`` if none."""
    try:
        return str(yf_shared._ERRORS.get(ticker, ""))[:80]
    except Exception:
        return ""


def extract_close(raw: pd.DataFrame) -> pd.Series:
    """Close series from a ``yfinance.download`` frame (legacy tail of
    ``_scarica_serie_singola_raw``): ``Adj Close`` when present in the first
    column level, else ``Close``; first column if still a frame; NaN dropped."""
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        field = "Adj Close" if "Adj Close" in lvl0 else "Close"
    else:
        field = "Adj Close" if "Adj Close" in raw.columns else "Close"
    # A MultiIndex first level selects a frame; the stubs only know the flat case.
    px = cast("pd.Series | pd.DataFrame", raw[field])
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    return px.dropna()


class YahooProvider:
    """``PriceProvider`` backed by ``yfinance.download``.

    Parameters
    ----------
    diagnostics:
        Where warnings are recorded (a new list when omitted).
    attempts:
        Download attempts per symbol (legacy ``tentativi``).
    sleep:
        Pause function used between attempts (injectable for tests).
    alternatives:
        Configured alternative Yahoo symbols per ticker (legacy
        ``TICKER_ALTERNATIVI``); the exchange rule table adds the same
        symbol on the fallback exchange.
    """

    name = "yahoo"

    def __init__(
        self,
        diagnostics: Diagnostics | None = None,
        attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        alternatives: Mapping[str, list[str]] | None = None,
    ) -> None:
        self.diagnostics: Diagnostics = Diagnostics() if diagnostics is None else diagnostics
        self.attempts = attempts
        self.sleep = sleep
        self.alternatives: dict[str, list[str]] = {
            k: list(v) for k, v in (alternatives or {}).items()
        }
        #: Requested ticker -> Yahoo symbol actually served (legacy
        #: ``_SIMBOLO_USATO``); filled when an alternative listing is used.
        self.symbol_used: dict[str, str] = {}

    # ------------------------------------------------------------ raw download
    def download(
        self, symbol: str, period: Period, interval: Interval, warn: bool = True
    ) -> pd.Series | None:
        """Download one close series with retries (legacy
        ``_scarica_serie_singola_raw``).

        Yahoo rate limiting makes ``yfinance.download`` return an empty frame
        instead of raising, so the call is repeated after a growing pause
        (2 s, 5 s, ...). When Yahoo says the symbol has no data ("possibly
        delisted") retrying is useless and the ladder stops at once.
        Exceptions count as a failed attempt with the exception text as error.
        """
        raw: pd.DataFrame | None = None
        error = ""
        for k in range(self.attempts):
            try:
                raw = yf.download(
                    symbol,
                    period=period,
                    interval=interval,
                    progress=False,
                    auto_adjust=True,
                    threads=False,
                )
                error = yfinance_error(symbol)
            except Exception as exc:
                raw, error = None, str(exc)[:80]
            if raw is not None and len(raw) > 0 and bool(raw.notna().any().any()):
                break
            raw = None
            if _NO_RETRY_RE.search(error):
                break
            if k < self.attempts - 1:
                self.sleep(RETRY_PAUSES[k])
        if raw is None:
            if error and warn and not _SILENT_RE.search(error):
                self.diagnostics.warn(
                    "yahoo_no_data",
                    f"Yahoo {symbol} ({period}/{interval}): {error}",
                    symbol=symbol,
                    period=period,
                    interval=interval,
                    error=error,
                )
            return None
        return extract_close(raw)

    # ------------------------------------------------------------ provider API
    def fetch(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> PriceSeries | None:
        """Series for ``symbol``, falling back to its alternative listings
        (Yahoo branch of legacy ``scarica_serie_singola``).

        The alternatives are tried only when the primary symbol itself has no
        data; a remembered alternative that later fails is not replaced.
        """
        used = self.symbol_used.get(symbol, symbol)
        series = self.download(used, period, interval)
        if series is None and used == symbol:
            candidates = alternatives(symbol, self.alternatives.get(symbol))
            for alt in candidates:
                series = self.download(alt, period, interval, warn=False)
                if series is not None:
                    self.symbol_used[symbol] = alt
                    used = alt
                    self.diagnostics.info(
                        "yahoo_alternative_used",
                        f"{symbol} has no data on Yahoo: using {alt} "
                        "(same instrument, other exchange)",
                        symbol=symbol,
                        alternative=alt,
                    )
                    break
            if series is None and candidates:
                self.diagnostics.warn(
                    "yahoo_no_alternative",
                    f"{symbol}: no data on Yahoo, not even on {', '.join(candidates)}",
                    symbol=symbol,
                    alternatives=list(candidates),
                )
        if series is None:
            return None
        return PriceSeries(
            series=series,
            symbol=symbol,
            source=self.name,
            resolved_symbol=used if used != symbol else None,
            currency=suffix_currency(used),
        )
