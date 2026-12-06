"""Rolling return / volatility / Sharpe of a portfolio value series (legacy
``_rd_rolling_metrics``).

Since v4.10 the statistics are weekly: the value series is resampled to
Friday closes (so holidays and weekend NAVs do not matter), returns are
annualised with 52 weeks and a window of ``m`` months is ``round(m * 52 / 12)``
weeks (see ``NOTES.md``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["RollingWindow", "rolling_metrics"]

_WEEKS_PER_YEAR = 52


@dataclass(frozen=True)
class RollingWindow:
    """Legacy ``_rd_rolling_metrics`` per-window summary dict."""

    last_return: float
    mean_return: float
    last_vol: float
    mean_vol: float
    last_sharpe: float
    mean_sharpe: float


def rolling_metrics(
    portfolio_value: pd.Series, windows_months: Sequence[int], risk_free_rate: float
) -> tuple[dict[int, RollingWindow | None], pd.Series]:
    """Rolling annualised return/vol/Sharpe of a portfolio value
    series, for each window in ``windows_months`` (legacy
    ``_rd_rolling_metrics``).

    Returns ``(by_window, weekly_returns)``; ``by_window[m]`` is ``None`` when
    the series is shorter than the ``m``-month window (``round(m * 52 / 12)``
    weeks).
    """
    rets = portfolio_value.resample("W-FRI").last().dropna().pct_change(fill_method=None).dropna()
    out: dict[int, RollingWindow | None] = {}
    for m in windows_months:
        win = max(2, round(m * _WEEKS_PER_YEAR / 12))
        if len(rets) < win:
            out[m] = None
            continue
        roll_mean = rets.rolling(win).mean() * _WEEKS_PER_YEAR
        roll_vol = rets.rolling(win).std(ddof=1) * np.sqrt(_WEEKS_PER_YEAR)
        roll_sharpe = (roll_mean - risk_free_rate) / roll_vol

        roll_mean_valid = roll_mean.dropna()
        roll_vol_valid = roll_vol.dropna()
        roll_sharpe_valid = roll_sharpe.dropna()
        out[m] = RollingWindow(
            last_return=float(roll_mean_valid.iloc[-1]) if roll_mean_valid.size else float("nan"),
            mean_return=float(roll_mean.mean()),
            last_vol=float(roll_vol_valid.iloc[-1]) if roll_vol_valid.size else float("nan"),
            mean_vol=float(roll_vol.mean()),
            last_sharpe=float(roll_sharpe_valid.iloc[-1])
            if roll_sharpe_valid.size
            else float("nan"),
            mean_sharpe=float(roll_sharpe.mean()),
        )
    return out, rets
