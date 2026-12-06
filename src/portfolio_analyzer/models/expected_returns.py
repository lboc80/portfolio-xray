"""The single expected-return estimator shared by mean-variance and the
efficient frontier (legacy ``stima_mu_attesi``).

The legacy comment is explicit about why this is one function, not two: mean-
variance and the frontier used to have different estimators, which made their
Sharpe ratios impossible to compare. CAGR historical return, shrunk towards a
long-term anchor, floored/capped, then discounted; cash-like instruments are
additionally capped at the risk-free rate (they should not "earn" the anchor).
"""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd
from pypfopt import expected_returns as _pypfopt_expected_returns

__all__ = ["shrunk_expected_returns"]


def shrunk_expected_returns(
    prices: pd.DataFrame,
    frequency: int,
    *,
    long_term_return: float,
    shrink_historical: float,
    shrink_anchor: float,
    floor: float,
    cap: float,
    discount: float,
    cash_like: Collection[str] = (),
    risk_free_rate: float | None = None,
) -> pd.Series:
    """CAGR historical return shrunk towards ``long_term_return``, then
    floored/capped and discounted (legacy ``stima_mu_attesi``).

    Parameters
    ----------
    prices:
        Price panel (one column per asset) at the estimation frequency.
    frequency:
        Periods per year of ``prices`` (52 for weekly, 252 for daily).
    cash_like:
        Column labels of money-market instruments; their estimated return is
        additionally capped at ``risk_free_rate`` (both must be given together).
    """
    mu = _pypfopt_expected_returns.mean_historical_return(prices, frequency=frequency)
    mu = shrink_historical * mu + shrink_anchor * long_term_return
    mu = mu.clip(lower=floor, upper=cap)
    mu = mu * discount
    if cash_like and risk_free_rate is not None:
        for ticker in mu.index:
            if ticker in cash_like:
                mu[ticker] = min(mu[ticker], risk_free_rate)
    result: pd.Series = mu
    return result
