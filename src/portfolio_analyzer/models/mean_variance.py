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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pypfopt.efficient_frontier import EfficientFrontier

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.models.expected_returns import shrunk_expected_returns

__all__ = [
    "MeanVarianceResult",
    "NetOfTaxResult",
    "bound_corners",
    "optimise",
    "optimise_net_of_tax",
]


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
    corners: tuple[str, ...] = ()
    """Weights the optimiser left on a bound: the constraint decides them, not
    the data (legacy ``_mv_avviso_angoli``)."""


@dataclass(frozen=True)
class NetOfTaxResult:
    """Mean-variance with the tax cost of selling in the objective."""

    weights: dict[str, float]
    expected_return: float
    expected_vol: float
    sharpe: float


def bound_corners(
    weights: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    tickers: Sequence[str],
    tolerance: float = 0.005,
) -> list[str]:
    """Which optimal weights sit on a (non-pinned) bound (legacy
    ``_mv_avviso_angoli``)."""
    out: list[str] = []
    for t in tickers:
        lo, hi = bounds[t]
        if lo == hi:
            continue
        w = weights.get(t, 0.0)
        if abs(w - hi) < tolerance and hi < 1.0:
            out.append(f"{t} at maximum ({hi:.0%})")
        elif abs(w - lo) < tolerance:
            out.append(f"{t} at minimum ({lo:.0%})")
    return out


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
    cash_like_yields: Mapping[str, float] | None = None,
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
        cash_like_yields=cash_like_yields,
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

    corners = bound_corners(weights, bounds, list(prices.columns))
    if corners:
        diagnostics.warn(
            "mv_on_constraints",
            "Solution on the bounds: " + ", ".join(corners) + ". The bounds decide these weights.",
            tickers=corners,
        )

    return MeanVarianceResult(
        mu=mu,
        weights=weights,
        expected_return=expected_return,
        expected_vol=expected_vol,
        sharpe=sharpe,
        method=method,
        diagnostics=diagnostics,
        corners=tuple(corners),
    )


def optimise_net_of_tax(
    prices: pd.DataFrame,
    bounds: Mapping[str, tuple[float, float]],
    frequency: int,
    *,
    current_weights: Mapping[str, float],
    tax_cost: Mapping[str, float],
    risk_aversion: float,
    risk_free_rate: float,
    long_term_return: float,
    shrink_historical: float,
    shrink_anchor: float,
    mu_floor: float,
    mu_cap: float,
    mu_discount: float,
    cash_like_yields: Mapping[str, float] | None = None,
) -> NetOfTaxResult:
    """Mean-variance with the tax cost of selling (legacy ``_mv_netto_tasse``).

    Quadratic utility ``mu.w - risk_aversion/2 w'Sw`` minus
    ``sum(tax_cost_i * max(0, w0_i - w_i))``: selling below the current weight
    costs ``rate * unrealised gain``, spread over the cost horizon (the caller
    passes that as ``tax_cost`` per unit of weight); buying costs nothing. The
    objective differs from max-Sharpe, so it is not directly comparable with
    :func:`optimise`; return and Sharpe are gross.
    """
    import cvxpy

    cp: Any = cvxpy  # cvxpy's stubs miss the atoms used below

    tickers = list(prices.columns)
    mu = shrunk_expected_returns(
        prices,
        frequency,
        long_term_return=long_term_return,
        shrink_historical=shrink_historical,
        shrink_anchor=shrink_anchor,
        floor=mu_floor,
        cap=mu_cap,
        discount=mu_discount,
        cash_like_yields=cash_like_yields,
    )
    cov = ledoit_wolf(prices, frequency)
    w0 = np.array([current_weights[t] for t in tickers], dtype=float)
    c = np.array([tax_cost[t] for t in tickers], dtype=float)

    def fiscal_cost(w: Any, w0: Any, c: Any) -> Any:
        return cp.sum(cp.multiply(c, cp.pos(w0 - w)))

    ef = EfficientFrontier(mu, cov, weight_bounds=[bounds[t] for t in tickers])
    ef.add_objective(fiscal_cost, w0=w0, c=c)
    ef.max_quadratic_utility(risk_aversion=risk_aversion)
    weights: dict[str, float] = dict(ef.clean_weights())
    ret, vol, sharpe = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free_rate)
    return NetOfTaxResult(weights=weights, expected_return=ret, expected_vol=vol, sharpe=sharpe)
