"""The single expected-return estimator shared by mean-variance and the
efficient frontier (legacy ``stima_mu_attesi``).

The legacy comment is explicit about why this is one function, not two: mean-
variance and the frontier used to have different estimators, which made their
Sharpe ratios impossible to compare. CAGR historical return, shrunk towards a
long-term anchor, floored/capped, then discounted; cash-like instruments get
their measured yield instead (they should not "earn" the anchor).
"""

from __future__ import annotations

from collections.abc import Mapping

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
    cash_like_yields: Mapping[str, float] | None = None,
) -> pd.Series:
    """CAGR historical return shrunk towards ``long_term_return``, then
    floored/capped and discounted (legacy ``stima_mu_attesi``).

    Parameters
    ----------
    prices:
        Price panel (one column per asset) at the estimation frequency.
    frequency:
        Periods per year of ``prices`` (52 for weekly, 252 for daily).
    cash_like_yields:
        Measured yield of each money-market column (see
        :func:`~portfolio_analyzer.models.money_market.money_market_yield`);
        it replaces the estimated return of that column.
    """
    mu = _pypfopt_expected_returns.mean_historical_return(prices, frequency=frequency)
    mu = shrink_historical * mu + shrink_anchor * long_term_return
    mu = mu.clip(lower=floor, upper=cap)
    mu = mu * discount
    for ticker in mu.index:
        if cash_like_yields and ticker in cash_like_yields:
            mu[ticker] = cash_like_yields[ticker]
    result: pd.Series = mu
    return result
