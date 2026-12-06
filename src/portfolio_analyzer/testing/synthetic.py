"""Deterministic synthetic market data for tests and fixtures.

Every series is a seeded geometric Brownian motion driven by one common market
factor plus idiosyncratic noise. The seed of each series is derived from its
key, so a series is identical whatever else has been generated and in whatever
order. The market factor carries a few deliberate drawdown regimes so that
historical stress windows (2008, 2020, 2022) produce meaningful losses.

Nothing here touches the network or the clock: the end date is explicit.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

__all__ = [
    "MARKET_REGIMES",
    "SeriesSpec",
    "SyntheticMarket",
    "inject_level_shift",
    "inject_transient_spike",
]

TRADING_DAYS = 252


@dataclass(frozen=True)
class SeriesSpec:
    """Parameters of one synthetic price series."""

    key: str
    start: date
    annual_drift: float = 0.07
    annual_vol: float = 0.16
    market_beta: float = 1.0
    initial_price: float = 100.0
    currency: str = "USD"
    holidays: tuple[str, ...] = ()
    """Month-day strings (``"12-26"``) removed from the calendar of this series."""
    terminal_price: float | None = None
    """If set, the series is rescaled so that its last observation equals this."""


#: Piecewise market-factor drift (annual) used to shape crisis windows.
MARKET_REGIMES: tuple[tuple[date, date, float], ...] = (
    (date(2007, 10, 9), date(2009, 3, 9), -0.55),
    (date(2009, 3, 10), date(2010, 12, 31), 0.30),
    (date(2020, 2, 19), date(2020, 3, 23), -3.20),
    (date(2020, 3, 24), date(2020, 12, 31), 0.60),
    (date(2022, 1, 3), date(2022, 10, 12), -0.30),
)

EUR_HOLIDAYS: tuple[str, ...] = ("12-24", "12-26", "12-31")
USD_HOLIDAYS: tuple[str, ...] = ("01-20", "07-04", "11-27")


def _seed(key: str, base: int) -> int:
    return (base * 1_000_003 + zlib.crc32(key.encode("utf-8"))) % (2**32)


def _drop_holidays(index: pd.DatetimeIndex, holidays: Iterable[str]) -> pd.DatetimeIndex:
    md = index.strftime("%m-%d")
    mask = ~np.isin(md, list(holidays))
    return pd.DatetimeIndex(index[mask])


@dataclass
class SyntheticMarket:
    """Factory of synthetic daily price series sharing one market factor.

    Parameters
    ----------
    end:
        Last calendar day of every series (the frozen ``as_of``).
    calendar_start:
        First day of the common market factor; every series starts on or after it.
    seed:
        Base seed; each series mixes it with a hash of its key.
    market_vol:
        Annual volatility of the common factor.
    """

    end: date
    calendar_start: date = date(1993, 1, 4)
    seed: int = 20250630
    market_vol: float = 0.15
    market_drift: float = 0.07
    _specs: dict[str, SeriesSpec] = field(default_factory=dict, init=False, repr=False)
    _aliases: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _cache: dict[str, pd.Series] = field(default_factory=dict, init=False, repr=False)
    _market: pd.Series | None = field(default=None, init=False, repr=False)

    # ----------------------------------------------------------------- registry
    def register(self, spec: SeriesSpec) -> None:
        if spec.start > self.end:
            raise ValueError(f"{spec.key}: start {spec.start} after end {self.end}")
        self._specs[spec.key] = spec
        self._cache.pop(spec.key, None)

    def register_all(self, specs: Iterable[SeriesSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def register_alias(self, key: str, target: str) -> None:
        """Make ``key`` return the series of ``target`` (same instrument, other id)."""
        if target not in self._specs:
            raise KeyError(target)
        self._aliases[key] = target

    def spec(self, key: str) -> SeriesSpec:
        return self._specs[self._aliases.get(key, key)]

    def has(self, key: str) -> bool:
        return key in self._specs or key in self._aliases

    @property
    def keys(self) -> list[str]:
        return sorted(set(self._specs) | set(self._aliases))

    # ----------------------------------------------------------------- factor
    @property
    def calendar(self) -> pd.DatetimeIndex:
        return pd.bdate_range(self.calendar_start, self.end)

    def market_log_returns(self) -> pd.Series:
        """Daily log returns of the common factor (business-day calendar)."""
        if self._market is None:
            idx = self.calendar
            rng = np.random.default_rng(_seed("__market__", self.seed))
            drift = np.full(len(idx), self.market_drift)
            for start, stop, regime in MARKET_REGIMES:
                mask = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(stop))
                drift[mask] = regime
            dt = 1.0 / TRADING_DAYS
            shocks = rng.standard_normal(len(idx))
            lr = (drift - 0.5 * self.market_vol**2) * dt + self.market_vol * np.sqrt(dt) * shocks
            self._market = pd.Series(lr, index=idx, name="__market__")
        return self._market

    # ----------------------------------------------------------------- series
    def series(self, key: str) -> pd.Series:
        """Daily close prices of ``key`` from its start to ``end`` (a copy)."""
        target = self._aliases.get(key, key)
        if target not in self._cache:
            self._cache[target] = self._build(self._specs[target])
        return self._cache[target].rename(key)

    def _build(self, spec: SeriesSpec) -> pd.Series:
        mkt = self.market_log_returns()
        idx = mkt.index[mkt.index >= pd.Timestamp(spec.start)]
        idx = _drop_holidays(pd.DatetimeIndex(idx), spec.holidays)
        rng = np.random.default_rng(_seed(spec.key, self.seed))
        dt = 1.0 / TRADING_DAYS
        beta = spec.market_beta
        systematic = beta * mkt.reindex(idx).to_numpy()
        # Idiosyncratic variance so that total variance matches annual_vol^2.
        idio_var = max(spec.annual_vol**2 - (beta * self.market_vol) ** 2, 1e-10)
        idio = np.sqrt(idio_var * dt) * rng.standard_normal(len(idx))
        # Re-centre the drift on the requested annual drift.
        drift_adj = (spec.annual_drift - beta * self.market_drift) * dt
        lr = systematic + idio + drift_adj
        lr[0] = 0.0
        prices = spec.initial_price * np.exp(np.cumsum(lr))
        if spec.terminal_price is not None:
            prices = prices * (spec.terminal_price / prices[-1])
        return pd.Series(prices, index=idx, name=spec.key)

    def fx_series(self, key: str, start: date, level: float, annual_vol: float) -> pd.Series:
        """Mean-reverting exchange-rate series (USD per 1 EUR style)."""
        idx = self.calendar[self.calendar >= pd.Timestamp(start)]
        rng = np.random.default_rng(_seed(key, self.seed))
        dt = 1.0 / TRADING_DAYS
        kappa = 1.5
        x = np.empty(len(idx))
        x[0] = 0.0
        shocks = rng.standard_normal(len(idx))
        for i in range(1, len(idx)):
            x[i] = x[i - 1] - kappa * x[i - 1] * dt + annual_vol * np.sqrt(dt) * shocks[i]
        return pd.Series(level * np.exp(x), index=idx, name=key)


# --------------------------------------------------------------------- anomalies
def inject_transient_spike(series: pd.Series, on: date, size: float, days: int = 2) -> pd.Series:
    """Multiply ``days`` observations from ``on`` by ``1 + size`` (a bad-data spike
    that reverts). Returns a new series."""
    s = series.copy()
    pos = s.index.searchsorted(pd.Timestamp(on))
    s.iloc[pos : pos + days] = s.iloc[pos : pos + days] * (1.0 + size)
    return s


def inject_level_shift(series: pd.Series, start: date, end: date, factor: float) -> pd.Series:
    """Multiply every observation in ``[start, end]`` by ``factor`` (a currency /
    scale error that does not revert within the window). Returns a new series."""
    s = series.copy()
    mask = (s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))
    s[mask] = s[mask] * factor
    return s
