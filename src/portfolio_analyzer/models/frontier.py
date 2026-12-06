"""Efficient frontier: random cloud, true constrained frontier, and what-if
scenarios (legacy ``_ef_parametri``, ``_ef_nuvola``, ``_ef_metriche``,
``_max_rendimento_fattibile``, ``_ef_punti_ottimi`` and
``_ef_applica_scenario``).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pypfopt.efficient_frontier import EfficientFrontier

from portfolio_analyzer.config.models import FrontierScenario
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.models.expected_returns import shrunk_expected_returns

__all__ = [
    "FrontierPoints",
    "OptimalPoint",
    "apply_scenario",
    "efficient_return_point",
    "max_feasible_return",
    "min_volatility_point",
    "optimal_points",
    "parameters",
    "portfolio_metrics",
    "random_cloud",
]


@dataclass(frozen=True)
class OptimalPoint:
    ret: float
    vol: float
    sharpe: float
    weights: dict[str, float]


@dataclass(frozen=True)
class FrontierPoints:
    min_vol: OptimalPoint | None
    max_sharpe: OptimalPoint | None
    frontier_vol: np.ndarray
    frontier_ret: np.ndarray
    max_feasible_return: float
    diagnostics: Diagnostics


def parameters(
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
) -> tuple[pd.Series, pd.DataFrame]:
    """``(mu, cov)`` with the same estimator as mean-variance (legacy
    ``_ef_parametri``), so Sharpe ratios are directly comparable."""
    mu = shrunk_expected_returns(
        prices,
        frequency,
        long_term_return=long_term_return,
        shrink_historical=shrink_historical,
        shrink_anchor=shrink_anchor,
        floor=floor,
        cap=cap,
        discount=discount,
        cash_like=cash_like,
        risk_free_rate=risk_free_rate,
    )
    cov = ledoit_wolf(prices, frequency)
    return mu, cov


def random_cloud(
    assets: Collection[str],
    mu: pd.Series,
    cov: pd.DataFrame,
    n_portfolios: int,
    seed: int,
    risk_free_rate: float,
) -> np.ndarray:
    """Vectorised Dirichlet random-portfolio cloud (legacy ``_ef_nuvola``).

    Returns a ``(3, n_portfolios)`` array of ``(vol, ret, sharpe)`` rows.
    Note (ported unchanged, see ``NOTES.md``): the cloud ignores the
    per-asset bounds that the true frontier respects; it is only drawn.
    """
    n_assets = len(assets)
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(n_assets), size=n_portfolios)
    ret = weights @ mu.to_numpy()
    vol = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov.to_numpy(), weights))
    return np.vstack([vol, ret, (ret - risk_free_rate) / vol])


def portfolio_metrics(
    weights: np.ndarray | Collection[float],
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
) -> tuple[float, float, float]:
    """``(ret, vol, sharpe)`` of one weight vector (legacy ``_ef_metriche``)."""
    w = np.asarray(weights, dtype=float)
    ret = float(mu.to_numpy() @ w)
    vol = float(np.sqrt(w @ cov.to_numpy() @ w))
    return ret, vol, (ret - risk_free_rate) / vol


def max_feasible_return(mu: Collection[float], bounds_list: list[tuple[float, float]]) -> float:
    """Maximum return under box bounds and weights summing to one: exact
    greedy allocation, everyone at their minimum, the remainder to the
    highest-``mu`` assets first (legacy ``_max_rendimento_fattibile``)."""
    mu_arr = np.asarray(mu, dtype=float)
    lo = np.array([b[0] for b in bounds_list], dtype=float)
    hi = np.array([b[1] for b in bounds_list], dtype=float)
    w = lo.copy()
    remainder = 1.0 - w.sum()
    for i in np.argsort(-mu_arr):
        add = min(hi[i] - w[i], remainder)
        w[i] += add
        remainder -= add
        if remainder <= 1e-12:
            break
    return float(mu_arr @ w)


def optimal_points(
    mu: pd.Series,
    cov: pd.DataFrame,
    bounds_list: list[tuple[float, float]],
    risk_free_rate: float,
    n_frontier_points: int = 40,
) -> FrontierPoints:
    """Constrained min-vol, max-Sharpe and the true efficient frontier
    (legacy ``_ef_punti_ottimi``).

    The frontier runs from the min-vol point's return (below is not
    efficient) to the maximum feasible return under the bounds, skipping any
    target-return grid point whose optimisation raises, exactly like the
    legacy's bare ``except: continue``.
    """
    diagnostics = Diagnostics()

    min_vol: OptimalPoint | None = None
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=bounds_list)
        ef.min_volatility()
        ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)
        min_vol = OptimalPoint(ret=ret, vol=vol, sharpe=sharpe, weights=dict(ef.clean_weights()))
    except Exception as exc:
        diagnostics.warn("frontier_min_vol_failed", f"MinVol failed: {exc}", exception=str(exc))

    max_sharpe: OptimalPoint | None = None
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=bounds_list)
        ef.max_sharpe(risk_free_rate=risk_free_rate)
        ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)
        max_sharpe = OptimalPoint(ret=ret, vol=vol, sharpe=sharpe, weights=dict(ef.clean_weights()))
    except Exception as exc:
        diagnostics.warn(
            "frontier_max_sharpe_failed", f"MaxSharpe failed: {exc}", exception=str(exc)
        )

    r_max_feasible = max_feasible_return(mu.to_numpy(), bounds_list)
    r_min_feasible = min_vol.ret if min_vol is not None else float(mu.min())

    frontier_vol: list[float] = []
    frontier_ret: list[float] = []
    for target in np.linspace(r_min_feasible, r_max_feasible, n_frontier_points):
        try:
            ef = EfficientFrontier(mu, cov, weight_bounds=bounds_list)
            ef.efficient_return(target_return=min(target, r_max_feasible - 1e-6))
            ret, vol, _ = ef.portfolio_performance(risk_free_rate=risk_free_rate)
            frontier_vol.append(vol)
            frontier_ret.append(ret)
        except Exception:
            continue

    return FrontierPoints(
        min_vol=min_vol,
        max_sharpe=max_sharpe,
        frontier_vol=np.array(frontier_vol),
        frontier_ret=np.array(frontier_ret),
        max_feasible_return=r_max_feasible,
        diagnostics=diagnostics,
    )


def min_volatility_point(
    mu: pd.Series,
    cov: pd.DataFrame,
    bounds_list: list[tuple[float, float]],
    risk_free_rate: float,
) -> OptimalPoint:
    """Constrained global minimum-variance portfolio. Raises the solver's
    exception when the bounds are infeasible (extension, not in the legacy)."""
    ef = EfficientFrontier(mu, cov, weight_bounds=bounds_list)
    ef.min_volatility()
    ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)
    return OptimalPoint(ret=ret, vol=vol, sharpe=sharpe, weights=dict(ef.clean_weights()))


def efficient_return_point(
    mu: pd.Series,
    cov: pd.DataFrame,
    bounds_list: list[tuple[float, float]],
    target_return: float,
    risk_free_rate: float,
) -> OptimalPoint:
    """Weights with the lowest volatility among those reaching
    ``target_return`` under the bounds (Markowitz; extension, not in the
    legacy). ``ValueError`` if the target is above the maximum feasible
    return or below the minimum-variance return (not efficient)."""
    r_max = max_feasible_return(mu.to_numpy(), bounds_list)
    if target_return > r_max + 1e-12:
        raise ValueError(
            f"target return {target_return:.2%} exceeds the maximum feasible {r_max:.2%}"
        )
    r_min = min_volatility_point(mu, cov, bounds_list, risk_free_rate).ret
    if target_return < r_min - 1e-9:
        raise ValueError(
            f"target return {target_return:.2%} is below the minimum-variance return {r_min:.2%}"
        )
    ef = EfficientFrontier(mu, cov, weight_bounds=bounds_list)
    ef.efficient_return(target_return=min(target_return, r_max - 1e-6))
    ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)
    return OptimalPoint(ret=ret, vol=vol, sharpe=sharpe, weights=dict(ef.clean_weights()))


def apply_scenario(
    scenario: FrontierScenario, values: Mapping[str, float]
) -> tuple[dict[str, float] | None, str]:
    """Apply one what-if reallocation to current instrument values (legacy
    ``_ef_applica_scenario``).

    Returns ``(new_values, description)``, or ``(None, reason)`` when the
    scenario references an instrument absent from ``values``.
    """
    tickers = set(values)
    involved = set(scenario.sell) | set(scenario.buy)
    missing = involved - tickers
    if missing:
        return None, f"missing tickers: {', '.join(sorted(missing))}"

    new_values = dict(values)
    proceeds = float(scenario.new_money)
    for ticker, amount in scenario.sell.items():
        eur = values[ticker] if amount == "all" else min(float(amount), values[ticker])
        new_values[ticker] -= eur
        proceeds += eur

    shares = scenario.buy
    total_shares = sum(shares.values()) or 1.0
    for ticker, share in shares.items():
        new_values[ticker] += proceeds * share / total_shares

    return new_values, f"moves EUR {proceeds:,.0f}"
