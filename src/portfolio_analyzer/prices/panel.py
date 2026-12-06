"""Price panels and multi-source series fetching (legacy ``scarica_prezzi``,
``scarica_serie_singola``, ``prezzi_modello`` and ``ricampiona_per_stima``).

The :class:`SeriesFetcher` orchestrates multiple
:class:`~portfolio_analyzer.prices.base.PriceProvider` sources according to
configuration (e.g. justETF first for portfolio ETFs, Yahoo Finance with
alternative listings and spike cleaning as fallback).
Panels are built by combining direct and extended series with
:func:`model_panel` and resampled for covariance estimation with
:func:`estimation_panel`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import Interval, Period, PriceProvider, PriceSeries
from portfolio_analyzer.prices.cache import SeriesCache
from portfolio_analyzer.prices.cleaning import remove_transient_spikes
from portfolio_analyzer.prices.splice import (
    ToEur,
    build_extended_panel,
)

__all__ = [
    "SeriesFetcher",
    "download_panel",
    "estimation_panel",
    "model_panel",
]

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


class SeriesFetcher:
    """Multi-source price fetcher with caching, source ordering and spike cleaning.

    Ports the orchestration of the legacy ``scarica_serie_singola``:
    1. Checks the :class:`~portfolio_analyzer.prices.cache.SeriesCache`.
    2. Tries sources in ``sources`` order (typically ``("justetf", "yahoo")``).
       - For ``"justetf"``: only consulted if an ISIN is known (directly or via
         ``isin_by_ticker``).
       - For ``"yahoo"``: fetches via :class:`~portfolio_analyzer.prices.yahoo.YahooProvider`
         (with alternative listings if the primary symbol is empty) and cleans
         transient spikes if ``interval == "1d"`` and a dot is present in the symbol.
    3. Memoises results and failures in cache.
    4. Records provenance in :attr:`price_source_by_ticker` and
       :attr:`yahoo_symbol_used`.

    Implements ``__call__`` so instances can be passed directly as a
    :data:`~portfolio_analyzer.prices.splice.SeriesFetcher`.
    """

    def __init__(
        self,
        sources: Sequence[str] = ("justetf", "yahoo"),
        *,
        yahoo: PriceProvider | None = None,
        justetf: PriceProvider | None = None,
        cache: SeriesCache | None = None,
        isin_by_ticker: Mapping[str, str] | None = None,
        spike_threshold: float | None = 0.08,
        diagnostics: Diagnostics | None = None,
    ) -> None:
        self.sources = list(sources)
        self.yahoo = yahoo
        self.justetf = justetf
        self.cache = SeriesCache() if cache is None else cache
        self.isin_by_ticker = dict(isin_by_ticker) if isin_by_ticker is not None else {}
        self.spike_threshold = spike_threshold
        self.diagnostics = Diagnostics() if diagnostics is None else diagnostics
        #: Requested ticker -> provenance label, e.g. "justETF" or "Yahoo (SWDA.MI)"
        self.price_source_by_ticker: dict[str, str] = {}
        #: Requested ticker -> alternative Yahoo symbol actually used (legacy _SIMBOLO_USATO)
        self.yahoo_symbol_used: dict[str, str] = {}

    def fetch(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> PriceSeries | None:
        """Fetch the :class:`PriceSeries` for ``symbol``, consulting the cache
        and trying configured sources in order."""
        key = (symbol, period, interval)
        if self.cache.contains(key):
            return self.cache.get(key)

        result: PriceSeries | None = None

        for src in self.sources:
            if src == "justetf" and self.justetf is not None:
                isin = self.isin_by_ticker.get(symbol)
                if isin is None and _ISIN_RE.match(symbol):
                    isin = symbol
                if isin is not None:
                    ps = self.justetf.fetch(isin, period=period, interval=interval)
                    if ps is not None and len(ps.series) > 0:
                        if symbol in self.isin_by_ticker:
                            self.price_source_by_ticker[symbol] = "justETF"
                        result = PriceSeries(
                            series=ps.series,
                            symbol=symbol,
                            source="justetf",
                            resolved_symbol=None,
                            currency=ps.currency or "EUR",
                        )
                        break

            elif src == "yahoo" and self.yahoo is not None:
                ps = self.yahoo.fetch(symbol, period=period, interval=interval)
                if ps is not None and len(ps.series) > 0:
                    used = ps.resolved_symbol or ps.symbol
                    if symbol in self.isin_by_ticker:
                        self.price_source_by_ticker[symbol] = f"Yahoo ({used})"
                    if ps.resolved_symbol is not None and ps.resolved_symbol != symbol:
                        self.yahoo_symbol_used[symbol] = ps.resolved_symbol

                    series = ps.series
                    if interval == "1d" and "." in used and self.spike_threshold is not None:
                        series = remove_transient_spikes(
                            series,
                            label=used,
                            threshold=self.spike_threshold,
                            diagnostics=self.diagnostics,
                        )

                    result = PriceSeries(
                        series=series,
                        symbol=symbol,
                        source="yahoo",
                        resolved_symbol=ps.resolved_symbol,
                        currency=ps.currency,
                    )
                    break

        self.cache.put(key, result)
        return result

    def get(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> pd.Series | None:
        """Fetch the close-price series for ``symbol`` (legacy ``scarica_serie_singola``)."""
        ps = self.fetch(symbol, period=period, interval=interval)
        return None if ps is None else ps.series.copy()

    def __call__(
        self, symbol: str, period: Period = "max", interval: Interval = "1d"
    ) -> pd.Series | None:
        """Callable protocol matching :data:`~portfolio_analyzer.prices.splice.SeriesFetcher`."""
        return self.get(symbol, period=period, interval=interval)


def download_panel(
    tickers: Sequence[str],
    fetcher: Callable[[str, Period, Interval], pd.Series | None],
    period: Period = "10y",
    interval: Interval = "1d",
) -> pd.DataFrame:
    """Download a panel of prices without proxy extension (legacy ``scarica_prezzi``).

    Returns a :class:`pandas.DataFrame` indexed by ascending date containing all
    tickers for which data was found.
    """
    series: dict[str, pd.Series] = {}
    for t in tickers:
        s = fetcher(t, period, interval)
        if s is not None and len(s) > 0:
            series[t] = s
    return pd.DataFrame(series).sort_index() if series else pd.DataFrame()


def model_panel(
    panel_or_tickers: pd.DataFrame | Sequence[str],
    *,
    years: int | None = None,
    tickers: Sequence[str] | None = None,
    fetch: Callable[[str, Period, Interval], pd.Series | None] | None = None,
    to_eur: ToEur | None = None,
    proxies: Mapping[str, str | None] | None = None,
    fallbacks: Mapping[str, str | None] | None = None,
    min_months_direct: int = 24,
    use_extension: bool = True,
    ffill_limit: int = 5,
    diagnostics: Diagnostics | None = None,
) -> pd.DataFrame:
    """Build or prepare the daily model price panel (legacy ``prezzi_modello``).

    Cuts the common history to ``years`` (measured from the last observation date
    backwards), forwards-fills missing dates for non-overlapping exchange holidays
    (up to ``ffill_limit`` days, default 5), and drops any remaining NaNs across assets.
    Crucially: **never back-fills (no ``bfill``)**, avoiding the distortion of
    artificially zero-volatility early periods for young funds.

    Parameters
    ----------
    panel_or_tickers:
        Either an existing DataFrame of prices or a sequence of ticker strings.
        If tickers are passed, ``fetch`` and ``to_eur`` must be provided.
    years:
        Number of look-back years from the last common date (e.g. 10). If ``None``,
        the full available panel is used.
    tickers:
        Optional subset/ordering of tickers to select.
    ffill_limit:
        Maximum consecutive missing days forward-filled (default 5).
    """
    if isinstance(panel_or_tickers, pd.DataFrame):
        px = panel_or_tickers
    else:
        if fetch is None or to_eur is None:
            raise ValueError("fetch and to_eur must be provided when passing ticker sequence")
        tkrs = list(panel_or_tickers)
        px_ext, _ = build_extended_panel(
            tkrs,
            fetch,
            to_eur,
            proxies or {},
            fallbacks or {},
            interval="1d",
            min_months_direct=min_months_direct,
            use_extension=use_extension,
            diagnostics=diagnostics,
        )
        if px_ext is None:
            raise RuntimeError("No prices available (data source unreachable?)")
        px = px_ext

    if tickers is not None:
        missing = [t for t in tickers if t not in px.columns]
        if missing:
            raise RuntimeError(f"Missing price series for: {missing}")
        px = px[list(tickers)]

    px = px.sort_index()
    # justETF can repeat the NAV on Saturdays and Sundays: weekdays only (v4.10).
    px = px.loc[pd.DatetimeIndex(px.index).dayofweek < 5]
    if len(px) == 0:
        raise RuntimeError("Empty price panel")

    if years is not None:
        cutoff = px.index[-1] - pd.DateOffset(years=years)
        px = px[px.index >= cutoff]

    # ffill only forward for exchange holidays, then drop dates where any asset is missing
    px = px.ffill(limit=ffill_limit).dropna()

    if len(px) == 0:
        raise RuntimeError("No common dates across all tickers in the specified window")

    return px


def estimation_panel(
    panel: pd.DataFrame,
    weekly: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Resample price panel for covariance estimation (legacy ``ricampiona_per_stima``).

    When ``weekly=True`` (default), resamples to Friday closes (``W-FRI``),
    reducing spurious decorrelation between US and European markets due to time-zone
    closing differences, and returns annual frequency 52. Otherwise returns the
    daily panel unchanged with annual frequency 252.
    """
    if weekly:
        return panel.resample("W-FRI").last().dropna(), 52
    return panel, 252
