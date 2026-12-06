"""Maximum drawdown, recovery time, and the buy-and-hold drawdown table
(legacy ``_max_drawdown``, ``_rd_drawdown_analysis``; recovery in calendar
days as of v4.10).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["DrawdownResult", "PortfolioDrawdown", "analyse_panel", "max_drawdown"]


@dataclass(frozen=True)
class DrawdownResult:
    """Legacy ``_max_drawdown`` dict, as a dataclass."""

    max_dd: float
    current_dd: float
    recovery_obs: int | None
    recovered: bool
    recovery_days: int | None = None


@dataclass(frozen=True)
class PortfolioDrawdown:
    """A :class:`DrawdownResult` plus the buy-and-hold total return and
    recovery factor (legacy ``_rd_drawdown_analysis`` portfolio row)."""

    max_dd: float
    current_dd: float
    recovery_obs: int | None
    recovered: bool
    total_return: float
    recovery_factor: float
    recovery_days: int | None = None


def max_drawdown(prices: pd.Series) -> DrawdownResult:
    """Max drawdown, current drawdown, and recovery time in observations
    from a price series (legacy ``_max_drawdown``).

    Fewer than two points after dropping NaN returns
    ``(0.0, 0.0, None, True)``.
    """
    s = prices.dropna()
    if len(s) < 2:
        return DrawdownResult(max_dd=0.0, current_dd=0.0, recovery_obs=None, recovered=True)

    # Positional (not label-based) throughout: `recovery_obs` is a count of
    # observations, and this sidesteps the pandas label/position ambiguity
    # for indices that are not a plain range.
    values = s.to_numpy(dtype=float)
    cummax = np.maximum.accumulate(values)
    dd = values / cummax - 1.0
    max_dd = float(dd.min())
    current_dd = float(dd[-1])

    i_trough = int(np.argmin(dd))
    peak_val = float(cummax[i_trough])
    after = values[i_trough:]
    recovered_at = np.flatnonzero(after >= peak_val)
    recovery_obs: int | None
    recovery_days: int | None = None
    if recovered_at.size:
        recovery_obs = int(recovered_at[0])
        recovered = True
        if isinstance(s.index, pd.DatetimeIndex):
            # Calendar days between trough and recovery (v4.10 ``recupero_giorni``).
            recovery_days = (s.index[i_trough + recovery_obs] - s.index[i_trough]).days
    else:
        recovery_obs = None
        recovered = False

    return DrawdownResult(
        max_dd=max_dd,
        current_dd=current_dd,
        recovery_obs=recovery_obs,
        recovered=recovered,
        recovery_days=recovery_days,
    )


def analyse_panel(
    prices: pd.DataFrame, weights: Mapping[str, float]
) -> tuple[pd.DataFrame, PortfolioDrawdown, pd.Series]:
    """Max DD, current DD and recovery factor for each asset and for the
    capital-weighted, buy-and-hold portfolio (legacy
    ``_rd_drawdown_analysis``).

    Returns ``(per_asset, portfolio, portfolio_value)``. ``weights`` is
    normalised to sum to one, in ``prices.columns`` order.
    """
    tickers = list(prices.columns)
    w = np.array([weights[t] for t in tickers], dtype=float)
    w = w / w.sum()

    rows = []
    for t in tickers:
        dd = max_drawdown(prices[t])
        s = prices[t].dropna()
        total_return = float(s.iloc[-1] / s.iloc[0] - 1) if len(s) > 1 else 0.0
        recovery_factor = total_return / abs(dd.max_dd) if dd.max_dd < 0 else float("nan")
        rows.append(
            {
                "Ticker": t,
                "max_dd": dd.max_dd,
                "current_dd": dd.current_dd,
                "recovery_obs": dd.recovery_obs,
                "recovered": dd.recovered,
                "recovery_days": dd.recovery_days,
                "total_return": total_return,
                "recovery_factor": recovery_factor,
            }
        )

    # Buy-and-hold portfolio: reconstruct the value from normalised prices.
    px_norm = prices / prices.iloc[0]
    port_val = (px_norm * w).sum(axis=1)
    dd_port = max_drawdown(port_val)
    total_return_p = float(port_val.iloc[-1] / port_val.iloc[0] - 1)
    recovery_factor_p = total_return_p / abs(dd_port.max_dd) if dd_port.max_dd < 0 else float("nan")
    portfolio = PortfolioDrawdown(
        max_dd=dd_port.max_dd,
        current_dd=dd_port.current_dd,
        recovery_obs=dd_port.recovery_obs,
        recovered=dd_port.recovered,
        total_return=total_return_p,
        recovery_factor=recovery_factor_p,
        recovery_days=dd_port.recovery_days,
    )

    return pd.DataFrame(rows), portfolio, port_val
