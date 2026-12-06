"""Constrained mean-variance optimisation with a minimum-volatility fallback
(legacy ``_ottimizza_con_fallback`` and ``_bl_ottimizza_mv``).

The legacy ``_ottimizza_con_fallback`` tries a constrained max-Sharpe
optimisation and, if the solver raises for any reason (e.g. no asset beats
the risk-free rate, making max-Sharpe infeasible), falls back to a fresh
constrained minimum-volatility optimisation. ``_bl_ottimizza_mv`` is the
mean-variance call site: it builds ``mu``/``S`` with the shared estimators
and calls the fallback helper with the portfolio's per-instrument bounds.
Both are ported here as a single function since the port has only one call
site for this exact combination (see ``ARCHITECTURE.md`` §3.4).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import pandas as pd
from pypfopt.efficient_frontier import EfficientFrontier

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.models.expected_returns import shrunk_expected_returns

__all__ = ["MeanVarianceResult", "optimise"]


@dataclass(frozen=True)
class MeanVarianceResult:
    """Result of the constrained mean-variance optimisation."""

    mu: pd.Series
    weights: dict[str, float]
    expected_return: float
    expected_vol: float
    sharpe: float
    method: str
    diagnostics: Diagnostics


def optimise(
    prices: pd.DataFrame,
    bounds: Mapping[str, tuple[float, float]],
    frequency: int,
    *,
    risk_free_rate: float,
    long_term_return: float,
    shrink_historical: float,
    shrink_anchor: float,
    mu_floor: float,
    mu_cap: float,
    mu_discount: float,
    cash_like: Collection[str] = (),
) -> MeanVarianceResult:
    """Constrained max-Sharpe optimisation with a minimum-volatility fallback
    (legacy ``_bl_ottimizza_mv`` calling ``_ottimizza_con_fallback``).

    ``risk_free_rate`` is used both for the max-Sharpe optimisation and for
    the performance report, exactly as every call site of the legacy script
    does (see ``NOTES.md``: the legacy hard-codes the module-global
    ``RISK_FREE`` in ``portfolio_performance``, which always equals the ``rf``
    passed to the optimiser at every real call site).
    """
    mu = shrunk_expected_returns(
        prices,
        frequency,
        long_term_return=long_term_return,
        shrink_historical=shrink_historical,
        shrink_anchor=shrink_anchor,
        floor=mu_floor,
        cap=mu_cap,
        discount=mu_discount,
        cash_like=cash_like,
        risk_free_rate=risk_free_rate,
    )
    cov = ledoit_wolf(prices, frequency)
    weight_bounds = [bounds[t] for t in prices.columns]

    diagnostics = Diagnostics()
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=weight_bounds)
        ef.max_sharpe(risk_free_rate=risk_free_rate)
        method = f"Max Sharpe (constrained, rf {risk_free_rate:.1%})"
    except Exception as exc:  # legacy catches any exception from the solver
        diagnostics.warn(
            "mv_fallback_min_volatility",
            f"Max Sharpe failed ({exc}). Falling back to minimum volatility.",
            exception=str(exc),
        )
        ef = EfficientFrontier(mu, cov, weight_bounds=weight_bounds)
        ef.min_volatility()
        method = "Minimum Variance (constrained)"

    weights: dict[str, float] = dict(ef.clean_weights())
    expected_return, expected_vol, sharpe = ef.portfolio_performance(
        verbose=False, risk_free_rate=risk_free_rate
    )

    return MeanVarianceResult(
        mu=mu,
        weights=weights,
        expected_return=expected_return,
        expected_vol=expected_vol,
        sharpe=sharpe,
        method=method,
        diagnostics=diagnostics,
    )
