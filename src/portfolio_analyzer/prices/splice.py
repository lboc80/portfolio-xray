"""Proxy extension of short price histories (legacy ``_serie_estesa_con_proxy``
and ``prepara_prezzi_estesi``).

A young fund has too little history for a covariance estimate or a historical
replay. Its series is extended backwards with the returns of a long-history
proxy: the proxy returns before the first direct return are concatenated with
the direct returns and a price index (base 100) is rebuilt from the result.
Splicing on returns preserves continuity and relative amplitude, not price
levels, which is what covariance and volatility need.

The functions here are pure: the caller injects a :data:`SeriesFetcher`
(which returns an already-cleaned close series, or ``None``) and a
:data:`ToEur` converter, so no download happens in this module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import Interval, Period
from portfolio_analyzer.prices.cleaning import fix_level_shifts_against_proxy

__all__ = [
    "DIRECT",
    "NOT_AVAILABLE",
    "SeriesFetcher",
    "ToEur",
    "build_extended_panel",
    "extend_with_proxy",
]

SeriesFetcher = Callable[[str, Period, Interval], "pd.Series | None"]
"""``fetch(ticker, period, interval)`` → cleaned close series, or ``None``."""

ToEur = Callable[[pd.Series, str, Interval], pd.Series]
"""``to_eur(series, ticker, interval)`` → the series converted to EUR."""

DIRECT = "direct"
"""Source label: direct history only (legacy ``diretto``)."""
NOT_AVAILABLE = "n/a"
"""Source label: nothing available, neither direct nor proxy (legacy ``n.d.``)."""

DAYS_PER_MONTH = 30.44


def _has_data(series: pd.Series | None) -> bool:
    return series is not None and len(series) > 0


def extend_with_proxy(
    ticker: str,
    fetch: SeriesFetcher,
    to_eur: ToEur,
    proxy: str | None,
    proxy_fallback: str | None,
    interval: Interval = "1d",
    min_months_direct: int = 24,
    diagnostics: Diagnostics | None = None,
) -> tuple[pd.Series | None, str | None]:
    """Build the extended price series of ``ticker``.

    Returns ``(series, source)`` where ``source`` is ``"direct"`` (direct
    history sufficient or no usable proxy), ``"extended:<proxy>"`` (proxy
    returns before the first direct return, then direct returns),
    ``"proxy:<proxy>"`` (no usable direct history) or ``None`` when nothing is
    available (then ``series`` is ``None`` too).

    The direct history is "sufficient" when ``proxy`` is ``None`` or when it
    spans at least ``min_months_direct * 5`` months (the legacy ``5x`` factor
    is kept as-is). The proxy (or ``proxy_fallback`` when the proxy has no
    data) is fetched with period ``"max"`` and converted with ``to_eur``.
    Direct returns are checked against the proxy with
    :func:`~portfolio_analyzer.prices.cleaning.fix_level_shifts_against_proxy`
    before the splice.
    """
    direct = fetch(ticker, "max", interval)
    direct_ok = _has_data(direct)
    months_direct = 0.0
    if direct is not None and direct_ok:
        first = pd.Timestamp(direct.index[0])
        last = pd.Timestamp(direct.index[-1])
        months_direct = (last - first).days / DAYS_PER_MONTH

    # Case 1: the direct history is already long enough -> no extension.
    if direct_ok and (proxy is None or months_direct >= min_months_direct * 5):
        return direct, DIRECT

    # Fetch the proxy (with fallback).
    proxy_series: pd.Series | None = None
    proxy_name: str | None = None
    if proxy:
        proxy_series = fetch(proxy, "max", interval)
        proxy_name = proxy
        if not _has_data(proxy_series) and proxy_fallback:
            proxy_name = proxy_fallback
            proxy_series = fetch(proxy_fallback, "max", interval)

    # Case 2: no usable proxy -> the direct series as it is.
    if proxy_series is None or proxy_name is None or not _has_data(proxy_series):
        return (direct, DIRECT) if direct_ok else (None, None)
    proxy_eur = to_eur(proxy_series, proxy_name, interval)

    # Case 3: no usable direct history -> proxy only.
    if direct is None or not direct_ok:
        return proxy_eur, f"proxy:{proxy_name}"

    # Case 4: splice. Proxy returns before the first direct return + direct.
    proxy_returns = proxy_eur.pct_change().dropna()
    direct_returns = direct.pct_change().dropna()
    first_direct = pd.Timestamp(direct_returns.index[0])
    proxy_before = proxy_returns[pd.to_datetime(proxy_returns.index) < first_direct]
    if len(proxy_before) == 0:
        # The proxy adds no history -> direct only.
        return direct, DIRECT
    direct_returns = fix_level_shifts_against_proxy(
        direct_returns, proxy_returns, ticker, interval, diagnostics
    )
    joined = pd.concat([proxy_before, direct_returns])
    joined = joined[~joined.index.duplicated(keep="last")].sort_index()
    # Rebuild a price index (base 100 at the start).
    prices = 100.0 * (1.0 + joined).cumprod()
    return prices, f"extended:{proxy_name}"


def build_extended_panel(
    tickers: Sequence[str],
    fetch: SeriesFetcher,
    to_eur: ToEur,
    proxies: Mapping[str, str | None],
    fallbacks: Mapping[str, str | None],
    interval: Interval = "1d",
    min_months_direct: int = 24,
    use_extension: bool = True,
    diagnostics: Diagnostics | None = None,
) -> tuple[pd.DataFrame | None, dict[str, str]]:
    """Price panel of ``tickers``, optionally extended with the proxies.

    Returns ``(panel, sources)`` with ``sources[ticker]`` one of ``"direct"``,
    ``"extended:<proxy>"``, ``"proxy:<proxy>"`` or ``"n/a"``. The panel is the
    outer join of the series (sorted index, no filling); ``None`` when no
    ticker has data.

    With ``use_extension=False`` the direct ``"max"`` series are used as they
    are and every source is ``"direct"``.
    """
    if not use_extension:
        direct: dict[str, pd.Series] = {}
        for t in tickers:
            s = fetch(t, "max", interval)
            if s is not None and len(s):
                direct[t] = s
        if not direct:
            return None, dict.fromkeys(tickers, DIRECT)
        return pd.DataFrame(direct).sort_index(), dict.fromkeys(tickers, DIRECT)
    series: dict[str, pd.Series] = {}
    sources: dict[str, str] = {}
    for t in tickers:
        s, source = extend_with_proxy(
            t,
            fetch,
            to_eur,
            proxies.get(t),
            fallbacks.get(t),
            interval=interval,
            min_months_direct=min_months_direct,
            diagnostics=diagnostics,
        )
        if s is not None and len(s) > 0:
            series[t] = s
            sources[t] = source or DIRECT
        else:
            sources[t] = NOT_AVAILABLE
    if not series:
        return None, sources
    return pd.DataFrame(series).sort_index(), sources
