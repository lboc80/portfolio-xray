"""justETF price source.

The performance-chart endpoint of the ETF page returns the relative change
since the first observation with dividends reinvested (total return). The
provider rebases it on the latest quote so the level is comparable with the
broker's prices, then cuts and resamples like every other source. Raw daily
series are memoised per ISIN, failures included, so a source that is down is
asked once per run.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import requests

from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.prices.base import Interval, Period, PriceSeries
from portfolio_xray.prices.http import UA_HEADERS
from portfolio_xray.prices.resample import cut_and_resample

__all__ = ["JustEtfProvider"]

API_URL = "https://www.justetf.com/api/etfs/{isin}/performance-chart"
PROFILE_URL = "https://www.justetf.com/it/etf-profile.html?isin={isin}"

SESSION_HEADERS: dict[str, str] = {
    "User-Agent": UA_HEADERS["User-Agent"],
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "it-IT,it;q=0.9,en;q=0.8",
}

#: Pause after each failed attempt, by attempt index.
RETRY_SLEEPS: tuple[float, float, float] = (1, 3, 0)
#: Politeness pause after every ISIN download (success or failure).
POLITENESS_SLEEP = 0.3


def _pause(seconds: float) -> None:
    """Default wait between requests; the tests replace it, their sources are fakes."""
    time.sleep(seconds)


class JustEtfProvider:
    """Daily total-return series per ISIN, in EUR, from justETF."""

    name = "justetf"

    def __init__(
        self,
        diagnostics: Diagnostics | None = None,
        today: date | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.diagnostics = diagnostics if diagnostics is not None else Diagnostics()
        self._today = today
        self._sleep = sleep if sleep is not None else _pause
        self._session: requests.Session | None = None
        self._raw: dict[str, pd.Series | None] = {}

    # ------------------------------------------------------------ session
    def _get_session(self) -> requests.Session:
        """One ``requests.Session`` per provider, created on first use."""
        if self._session is None:
            s = requests.Session()
            s.headers.update(SESSION_HEADERS)
            self._session = s
        return self._session

    # ------------------------------------------------------------ download
    def daily(self, isin: str) -> pd.Series | None:
        """Raw daily series for ``isin`` (memoised, ``None`` when the source
        failed three times)."""
        if isin in self._raw:
            return self._raw[isin]
        url = API_URL.format(isin=isin)
        today = self._today if self._today is not None else date.today()
        params = {
            "locale": "it",
            "currency": "EUR",
            "valuesType": "RELATIVE_CHANGE",
            "reduceData": "false",
            "includeDividends": "true",
            "features": "DIVIDENDS",
            "dateFrom": "2000-01-01",
            "dateTo": today.isoformat(),
        }
        referer = PROFILE_URL.format(isin=isin)
        sess = self._get_session()
        series: pd.Series | None = None
        error = ""
        for attempt in range(3):
            try:
                if attempt == 1:
                    # Some blocks clear after opening the page first (technical
                    # session cookies, kept in memory by the Session).
                    sess.get(referer, timeout=30)
                r = sess.get(url, params=params, timeout=40, headers={"Referer": referer})
                if r.status_code != 200:
                    raise ValueError(f"HTTP {r.status_code}")
                series = _parse_chart(r.json(), isin)
                break
            except Exception as e:  # the legacy retries on anything
                error = str(e)[:80]
                self._sleep(RETRY_SLEEPS[attempt])
        if series is None:
            self.diagnostics.warn(
                "justetf_failed", f"justETF {isin}: {error}", isin=isin, error=error
            )
        self._raw[isin] = series
        self._sleep(POLITENESS_SLEEP)
        return series

    # ------------------------------------------------------------ provider
    def fetch(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> PriceSeries | None:
        """``symbol`` is the ISIN; the series is in EUR."""
        out = cut_and_resample(self.daily(symbol), period, interval)
        if out is None:
            return None
        return PriceSeries(out, symbol=symbol, source=self.name, currency="EUR")


def _parse_chart(payload: dict[str, object], isin: str) -> pd.Series:
    """Rebase the relative-change series on the latest quote."""
    raw_points = payload.get("series")
    points: list[dict[str, object]] = (
        [p for p in raw_points if isinstance(p, dict)] if isinstance(raw_points, list) else []
    )
    if len(points) < 2:
        raise ValueError("empty series")
    idx = pd.to_datetime([str(p["date"]) for p in points])
    rel = np.array([float(_raw(p["value"])) for p in points])
    index = 1.0 + rel / 100.0
    latest = _raw(payload.get("latestQuote")) or _raw(payload.get("price"))
    scale = float(latest) / index[-1] if latest else 100.0
    series = pd.Series(index * scale, index=idx, name=isin)
    dedup: pd.Series = series[~series.index.duplicated(keep="last")]
    return dedup.sort_index()


def _raw(value: object) -> Any:
    """``value["raw"]`` when ``value`` is a dict (``None`` when absent, so that
    the legacy ``or`` fallback chain applies)."""
    return value.get("raw") if isinstance(value, dict) else None
