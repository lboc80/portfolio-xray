"""Fake network layer shared by the test suite and the reference generator.

The fakes reproduce the *response shapes* the code parses — a yfinance
``download`` frame, the justETF performance-chart JSON, the ECB CSV export,
issuer holdings files — from the deterministic series of
:mod:`portfolio_xray.testing.synthetic`. They record every call so tests
can assert on retry and fallback behaviour, and they never open a socket.

Two entry points:

* :class:`FakeYahoo` replaces ``yfinance.download``.
* :class:`FakeHttp` is a tiny URL router standing in for ``requests.get`` and
  ``requests.Session``; :func:`justetf_routes` and :func:`ecb_route` register
  the price endpoints on it (issuer endpoints live in :mod:`.issuer_fakes`).

:func:`activate` patches ``yfinance`` and ``requests`` for a ``with`` block.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import requests

from portfolio_xray.testing.synthetic import SyntheticMarket

__all__ = [
    "FakeHttp",
    "FakeResponse",
    "FakeSession",
    "FakeYahoo",
    "SeriesTransform",
    "activate",
    "cut_period",
    "ecb_route",
    "justetf_routes",
    "resample_like_yahoo",
]

SeriesTransform = Callable[[pd.Series], pd.Series]
Handler = Callable[[str, dict[str, Any]], "FakeResponse"]
Matcher = Callable[[str], bool]

ECB_URL_PREFIX = "https://data-api.ecb.europa.eu/service/data/EXR/"
JUSTETF_API_RE = re.compile(r"https://www\.justetf\.com/api/etfs/([A-Z0-9]{12})/performance-chart")
JUSTETF_PROFILE_PREFIX = "https://www.justetf.com/"


# ------------------------------------------------------------------ helpers
def cut_period(series: pd.Series, period: str | None) -> pd.Series:
    """Cut a daily series like a Yahoo ``period`` argument would.

    ``max``/``None`` keep everything; ``Nd`` keeps the last ``N`` trading rows;
    ``Nmo``/``Ny`` keep the observations after ``end - N`` months/years.
    """
    if period in (None, "max") or len(series) == 0:
        return series
    m = re.fullmatch(r"(\d+)(d|mo|m|y)", str(period))
    if not m:
        raise ValueError(f"unsupported period {period!r}")
    n, unit = int(m.group(1)), m.group(2)
    if unit == "d":
        return series.iloc[-n:]
    offset = pd.DateOffset(months=n) if unit in ("mo", "m") else pd.DateOffset(years=n)
    cut: pd.Series = series[series.index >= series.index[-1] - offset]
    return cut


def resample_like_yahoo(series: pd.Series, interval: str) -> pd.Series:
    """Resample a daily series to Yahoo-style weekly (Monday-labelled) or
    monthly (first-of-month) bars."""
    if interval == "1d":
        return series
    if interval == "1wk":
        return series.resample("W-MON", label="left", closed="left").last().dropna()
    if interval == "1mo":
        return series.resample("MS").last().dropna()
    raise ValueError(f"unsupported interval {interval!r}")


def _apply(series: pd.Series, transforms: Iterable[SeriesTransform]) -> pd.Series:
    for fn in transforms:
        series = fn(series)
    return series


# ------------------------------------------------------------------ Yahoo
@dataclass
class FakeYahoo:
    """Stand-in for ``yfinance.download`` backed by a :class:`SyntheticMarket`.

    Parameters
    ----------
    market:
        Source of price series (looked up by ticker).
    extra:
        Additional series by ticker (e.g. ``EURUSD=X``) not in the market.
    unavailable:
        Tickers that behave as delisted: empty frame + "possibly delisted" error.
    flaky:
        ``{ticker: n}`` — the first ``n`` calls return an empty frame with a
        rate-limit style error, later calls succeed (exercises retries).
    anomalies:
        ``{ticker: [transform, ...]}`` applied to the daily series before the
        period cut and resampling (bad-data spikes, level shifts).
    """

    market: SyntheticMarket
    extra: dict[str, pd.Series] = field(default_factory=dict)
    unavailable: set[str] = field(default_factory=set)
    flaky: dict[str, int] = field(default_factory=dict)
    anomalies: dict[str, list[SeriesTransform]] = field(default_factory=dict)
    calls: list[tuple[str, str | None, str]] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    _flaky_seen: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def has(self, ticker: str) -> bool:
        return ticker in self.extra or self.market.has(ticker)

    def daily(self, ticker: str) -> pd.Series:
        base = self.extra[ticker].copy() if ticker in self.extra else self.market.series(ticker)
        return _apply(base, self.anomalies.get(ticker, ()))

    def download(
        self,
        tickers: str,
        period: str | None = "max",
        interval: str = "1d",
        **_: Any,
    ) -> pd.DataFrame:
        """Mimic ``yfinance.download`` for a single ticker (``auto_adjust=True``)."""
        ticker = str(tickers)
        self.calls.append((ticker, period, interval))
        self.errors.pop(ticker, None)
        if ticker in self.unavailable or not self.has(ticker):
            self.errors[ticker] = (
                f"{ticker}: possibly delisted; no price data found (period={period})"
            )
            return pd.DataFrame()
        seen = self._flaky_seen.get(ticker, 0)
        if seen < self.flaky.get(ticker, 0):
            self._flaky_seen[ticker] = seen + 1
            self.errors[ticker] = "Too Many Requests. Rate limited. Try after a while."
            return pd.DataFrame()
        s = resample_like_yahoo(cut_period(self.daily(ticker), period), interval)
        idx = pd.DatetimeIndex(s.index, name="Date")
        values = s.to_numpy(dtype=float)
        columns = pd.MultiIndex.from_tuples(
            [(f, ticker) for f in ("Open", "High", "Low", "Close", "Volume")],
            names=["Price", "Ticker"],
        )
        data = np.column_stack([values, values, values, values, np.zeros(len(values))])
        return pd.DataFrame(data, index=idx, columns=columns)


# ------------------------------------------------------------------ HTTP
def _prefix_matcher(prefix: str) -> Matcher:
    def match(url: str) -> bool:
        return url.startswith(prefix)

    return match


@dataclass
class FakeResponse:
    """The subset of ``requests.Response`` the code reads."""

    status_code: int = 200
    content: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    url: str = ""

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise FakeHttpError(f"HTTP {self.status_code} for {self.url}")


class FakeHttpError(requests.HTTPError):
    """Raised by :meth:`FakeResponse.raise_for_status` like ``requests.HTTPError``."""


@dataclass
class FakeHttp:
    """URL router replacing ``requests.get``.

    Routes are tried in registration order; the first matcher accepting the URL
    handles it. Unrouted URLs get a 404 response (never a real request).
    """

    routes: list[tuple[Matcher, Handler]] = field(default_factory=list)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def add(self, matcher: str | Matcher, handler: Handler) -> None:
        if isinstance(matcher, str):
            self.routes.append((_prefix_matcher(matcher), handler))
        else:
            self.routes.append((matcher, handler))

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        **_: Any,
    ) -> FakeResponse:
        del headers, timeout
        params = dict(params or {})
        self.calls.append((url, params))
        for matcher, handler in self.routes:
            if matcher(url):
                resp = handler(url, params)
                resp.url = resp.url or url
                return resp
        return FakeResponse(status_code=404, content=b"not routed", url=url)

    def session(self) -> FakeSession:
        return FakeSession(self)


@dataclass
class FakeSession:
    """Stand-in for ``requests.Session`` delegating to a :class:`FakeHttp`."""

    http: FakeHttp
    headers: dict[str, str] = field(default_factory=dict)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        return self.http.get(url, **kwargs)

    def close(self) -> None:
        return None

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ------------------------------------------------------------------ routes
def justetf_routes(
    http: FakeHttp,
    market: SyntheticMarket,
    unavailable: Iterable[str] = (),
    anomalies: dict[str, list[SeriesTransform]] | None = None,
) -> None:
    """Serve the justETF performance-chart endpoint for every ISIN in ``market``.

    The JSON carries the relative change (dividends included) from the first
    observation and the latest quote, exactly what the parser rebases on.
    ISINs in ``unavailable`` answer HTTP 500; the profile page answers 200 HTML.
    """
    missing = set(unavailable)
    anomalies = anomalies or {}

    def api(url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        m = JUSTETF_API_RE.match(url)
        isin = m.group(1) if m else ""
        if isin in missing or not market.has(isin):
            return FakeResponse(status_code=500, content=b"unavailable", url=url)
        s = _apply(market.series(isin), anomalies.get(isin, ()))
        rel = (s / float(s.iloc[0]) - 1.0) * 100.0
        days = pd.DatetimeIndex(rel.index).strftime("%Y-%m-%d")
        payload = {
            "series": [
                {"date": day, "value": {"raw": float(v)}}
                for day, v in zip(days, rel.to_numpy(), strict=True)
            ],
            "latestQuote": {"raw": float(s.iloc[-1])},
        }
        return FakeResponse(content=json.dumps(payload).encode("utf-8"), url=url)

    def profile(url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        return FakeResponse(content=b"<html><title>ETF profile</title></html>", url=url)

    http.add(lambda url: JUSTETF_API_RE.match(url) is not None, api)
    http.add(JUSTETF_PROFILE_PREFIX, profile)


def ecb_route(http: FakeHttp, fx: pd.Series, available: bool = True) -> None:
    """Serve the ECB EUR/USD reference-rate CSV (``TIME_PERIOD``/``OBS_VALUE``)."""

    def handler(url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        if not available:
            return FakeResponse(status_code=503, content=b"unavailable", url=url)
        buf = io.StringIO()
        buf.write("KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n")
        days = pd.DatetimeIndex(fx.index).strftime("%Y-%m-%d")
        for day, v in zip(days, fx.to_numpy(), strict=True):
            buf.write(f"EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,{day},{v:.4f}\n")
        return FakeResponse(
            content=buf.getvalue().encode("utf-8"), headers={"Content-Type": "text/csv"}, url=url
        )

    http.add(ECB_URL_PREFIX, handler)


# ------------------------------------------------------------------ patching
@contextmanager
def activate(yahoo: FakeYahoo | None = None, http: FakeHttp | None = None) -> Iterator[None]:
    """Patch ``yfinance.download``/``yfinance.shared._ERRORS`` and
    ``requests.get``/``requests.Session`` for the duration of the block."""
    import requests
    import yfinance
    import yfinance.shared

    with ExitStack() as stack:
        if yahoo is not None:
            stack.enter_context(mock.patch.object(yfinance, "download", yahoo.download))
            stack.enter_context(mock.patch.object(yfinance.shared, "_ERRORS", yahoo.errors))
        if http is not None:
            stack.enter_context(mock.patch.object(requests, "get", http.get))
            stack.enter_context(mock.patch.object(requests, "Session", http.session))
        yield
