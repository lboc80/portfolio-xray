"""Monte Carlo simulation of the total portfolio value.

Everything here is pure: the caller passes an already-fetched,
already-spliced monthly price panel and already-fetched, already-EUR-converted
candidate series, and nothing is downloaded.

Every simulation takes its RNG ``seed`` as an explicit parameter. The caller
passes ``MC_SEED`` for the GBM simulation, ``MC_SEED + 1`` for the bootstrap
and ``MC_SEED + 2`` for the multivariate simulation, so the three simulations
stay independent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.fixed_income.settlement import target_holidays

__all__ = [
    "MonteCarloParameters",
    "MonteCarloSummary",
    "complete_months",
    "estimate_parameters",
    "market_history",
    "rebalance_steps",
    "simulate_bootstrap",
    "simulate_gbm",
    "simulate_multivariate",
    "summarise",
]


@dataclass(frozen=True)
class MonteCarloParameters:
    """Per-asset and portfolio-level parameters estimated on the full
    (extended) monthly price history."""

    portfolio_returns: np.ndarray
    mu_portfolio: float
    sigma_portfolio: float
    asset_order: list[str]
    mu_annual: np.ndarray
    cov_annual: np.ndarray
    weights: np.ndarray
    per_asset: dict[str, tuple[float, float]]
    diagnostics: Diagnostics


@dataclass(frozen=True)
class MonteCarloSummary:
    """Summary statistics of the final-value distribution of a trajectory
    matrix, plus the loss probabilities."""

    percentiles: dict[int, float]
    cagr: float
    cvar5: float
    prob_below_capital: float
    prob_doubling: float


_PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


def complete_months[P: (pd.DataFrame, pd.Series)](prices: P, as_of: date) -> P:
    """Drop the month still open at ``as_of``: a
    partial month must not count as a full monthly return.

    A month is closed once ``as_of`` is past its last Milan trading day (the
    legacy also closes it on that day itself after 17:30; ``as_of`` has no
    time here, so that day counts as still open).
    """
    ref = pd.Timestamp(as_of)
    last = (ref + pd.offsets.MonthEnd(0)).date()
    while last.weekday() >= 5 or last in target_holidays(last.year, milan=True):
        last -= timedelta(days=1)
    closed = as_of > last
    limit = ref.to_period("M") if closed else ref.to_period("M") - 1
    return prices.loc[pd.to_datetime(prices.index).to_period("M") <= limit].copy()


def estimate_parameters(
    monthly_panel: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    cash_like_yields: Mapping[str, float] | None = None,
    min_months: int,
    mu_cap: float,
    mu_floor: float,
    mu_default: float,
    mu_discount: float,
    as_of: date | None = None,
) -> MonteCarloParameters:
    """Per-asset mu/sigma and portfolio-level Monte Carlo parameters, given an
    already-fetched, already-spliced monthly price panel.

    ``monthly_panel`` must have one column per ticker of ``weights``, in the
    same order (``list(monthly_panel.columns) == list(weights)``). With
    ``as_of`` the month still open is dropped first; fewer than two complete
    months raise ``ValueError``.
    """
    tickers = list(weights)
    if list(monthly_panel.columns) != tickers:
        raise ValueError(
            "monthly_panel columns must match list(weights) exactly and in "
            f"order: got {list(monthly_panel.columns)!r}, expected {tickers!r}"
        )
    if as_of is not None:
        monthly_panel = complete_months(monthly_panel, as_of)
        if len(monthly_panel) < 2:
            raise ValueError("Fewer than two complete months for the simulations")
    raw_weights = np.array([weights[t] for t in tickers], dtype=float)
    raw_weights = raw_weights / raw_weights.sum()

    diagnostics = Diagnostics()
    mu_asset: dict[str, float] = {}
    sig_asset: dict[str, float] = {}
    for t in tickers:
        r = monthly_panel[t].dropna().pct_change().dropna()
        months = len(r)
        sig_a = float(r.std(ddof=1) * np.sqrt(12))
        if cash_like_yields and t in cash_like_yields:
            # A money-market fund earns today's measured rate, not its history
            # discounted; the volatility floor keeps the covariance positive.
            mu_asset[t] = float(cash_like_yields[t])
            sig_asset[t] = max(sig_a, 1e-4)
            continue
        if months < min_months:
            mu_use = mu_default
            diagnostics.warn(
                "mc_young_listing_default",
                f"{t}: only {months} months of history (< {min_months}); "
                f"using the default annual return {mu_default:.1%}.",
                ticker=t,
                months=months,
                min_months=min_months,
                default_return=mu_default,
            )
        else:
            mu_raw = (1 + r.mean()) ** 12 - 1
            mu_use = max(mu_floor, min(mu_cap, mu_raw * mu_discount))
        mu_asset[t] = float(mu_use)
        sig_asset[t] = sig_a

    common_returns = monthly_panel.pct_change(fill_method=None).dropna()
    corr_np = common_returns.corr().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(corr_np, 1.0)
    corr = pd.DataFrame(corr_np, index=common_returns.columns, columns=common_returns.columns)

    mu_p = float(np.sum([raw_weights[i] * mu_asset[tickers[i]] for i in range(len(tickers))]))
    sig_vec = np.array([sig_asset[t] for t in common_returns.columns])
    ordered_weights = np.array([raw_weights[tickers.index(c)] for c in common_returns.columns])
    cov = np.outer(sig_vec, sig_vec) * corr.to_numpy()
    sig_p = float(np.sqrt(float(ordered_weights @ cov @ ordered_weights)))
    port_rets = common_returns.to_numpy() @ ordered_weights

    asset_order = list(common_returns.columns)
    mu_annual = np.array([mu_asset[t] for t in asset_order])
    per_asset = {t: (mu_asset[t], sig_asset[t]) for t in tickers}

    return MonteCarloParameters(
        portfolio_returns=port_rets,
        mu_portfolio=mu_p,
        sigma_portfolio=sig_p,
        asset_order=asset_order,
        mu_annual=mu_annual,
        cov_annual=cov,
        weights=ordered_weights,
        per_asset=per_asset,
        diagnostics=diagnostics,
    )


def simulate_gbm(
    equity_value: float,
    fixed_income_value: float,
    mu_equity: float,
    sigma_equity: float,
    fi_return: float,
    fi_vol: float,
    contribution: float,
    *,
    horizon_years: int,
    n_simulations: int,
    steps_per_year: int,
    seed: int,
) -> np.ndarray:
    """Geometric Brownian motion for the equity sleeve, arithmetic normal
    steps for the fixed-income sleeve. The annual
    return is compounded: the log drift is ``log(1 + mu) - sigma^2 / 2`` so the
    median-consistent GBM reproduces ``mu`` (v4.10)."""
    rng = np.random.default_rng(seed)
    n = horizon_years * steps_per_year
    dt = 1 / steps_per_year
    z_eq = rng.normal(
        (np.log1p(mu_equity) - 0.5 * sigma_equity**2) * dt,
        sigma_equity * np.sqrt(dt),
        (n_simulations, n),
    )
    fi_step = (1 + fi_return) ** dt - 1
    z_fi = rng.normal(fi_step, fi_vol * np.sqrt(dt), (n_simulations, n))

    eq = np.full(n_simulations, float(equity_value))
    fi = np.full(n_simulations, float(fixed_income_value))
    traj = np.zeros((n_simulations, n))
    for t in range(n):
        eq = eq * np.exp(z_eq[:, t]) + contribution
        fi = fi * (1 + z_fi[:, t])
        traj[:, t] = eq + fi
    return traj


def market_history(
    candidates: Sequence[pd.Series | None],
    min_months: int = 120,
    as_of: date | None = None,
) -> np.ndarray | None:
    """Monthly return history of the *longest* candidate with at least
    ``min_months`` observations (each candidate is an already-fetched,
    already-EUR-converted monthly price series, or ``None``). The longest
    series is picked rather than the first one that qualifies, so a crisis is
    not left out. With
    ``as_of`` the open month is dropped from every candidate first."""
    best: np.ndarray | None = None
    for s in candidates:
        if s is None:
            continue
        try:
            if as_of is not None:
                s = complete_months(s, as_of)
            r = s.pct_change(fill_method=None).dropna().to_numpy()
        except Exception:
            continue
        if len(r) >= min_months and (best is None or len(r) > len(best)):
            best = r
    return best


def simulate_bootstrap(
    equity_value: float,
    fixed_income_value: float,
    portfolio_returns: np.ndarray,
    fi_return: float,
    fi_vol: float,
    contribution: float,
    mu_target: float,
    sigma_target: float,
    market_returns: np.ndarray | None = None,
    *,
    horizon_years: int,
    n_simulations: int,
    block: int,
    steps_per_year: int,
    seed: int,
) -> np.ndarray:
    """Vectorised block bootstrap: contiguous
    blocks of ``block`` months, drawn from ``market_returns`` rescaled onto
    ``(mu_target, sigma_target)`` when it has at least 120 observations,
    otherwise from ``portfolio_returns`` as they are."""
    rng = np.random.default_rng(seed)
    n = horizon_years * steps_per_year
    n_sim = n_simulations
    fi_step = (1 + fi_return) ** (1 / steps_per_year) - 1

    if market_returns is not None and len(market_returns) >= 120:
        base = np.asarray(market_returns, dtype=float)
        mu_b = base.mean()
        sig_b = base.std(ddof=1)
        mu_t_m = (1 + mu_target) ** (1 / 12) - 1
        sig_t_m = sigma_target / np.sqrt(12)
        base = (base - mu_b) / sig_b * sig_t_m + mu_t_m
    else:
        base = np.asarray(portfolio_returns, dtype=float)

    if len(base) < block:
        raise ValueError(f"History too short for the bootstrap ({len(base)} months)")

    n_blocks = int(np.ceil(n / block))
    max_start = len(base) - block
    starts = rng.integers(0, max_start + 1, size=(n_sim, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_sim, -1)[:, :n]
    seq = base[idx]  # (n_sim, n)
    fi_r = fi_step + rng.normal(0, fi_vol / np.sqrt(steps_per_year), size=(n_sim, n))
    fi = fixed_income_value * np.cumprod(1 + fi_r, axis=1)
    if contribution:
        eq = np.empty((n_sim, n))
        cur = np.full(n_sim, float(equity_value))
        for t in range(n):
            cur = cur * (1 + seq[:, t]) + contribution
            eq[:, t] = cur
    else:
        eq = equity_value * np.cumprod(1 + seq, axis=1)
    result: np.ndarray = eq + fi
    return result


def rebalance_steps(
    mode: Literal["annual", "semiannual"] | None, horizon_years: int, steps_per_year: int
) -> set[int]:
    """Monthly step indices at which the equity sleeve is rebalanced to its
    target weights. Index ``t - 1``:
    right after month 12, 24, ... (v4.10; v4.6 rebalanced one step later)."""
    if mode == "annual":
        every = steps_per_year
    elif mode == "semiannual":
        every = steps_per_year // 2
    else:
        return set()
    n = horizon_years * steps_per_year
    return {t - 1 for t in range(every, n, every)}


def simulate_multivariate(
    equity_value: float,
    fixed_income_value: float,
    params: MonteCarloParameters,
    fi_return: float,
    fi_vol: float,
    contribution: float,
    rebalancing: Literal["annual", "semiannual"] | None,
    *,
    horizon_years: int,
    steps_per_year: int,
    n_simulations: int,
    seed: int,
) -> np.ndarray:
    """Multivariate Monte Carlo: correlated per-asset monthly returns are
    applied to the equity positions, which are optionally rebalanced to their
    initial target weights.

    Preserves the legacy's exact per-step RNG call order (``standard_normal``
    for the asset returns, then ``normal`` for the fixed-income sleeve, every
    step) since that interleaving is what makes the seeded output
    reproducible.
    """
    rng = np.random.default_rng(seed)
    n_asset = len(params.asset_order)
    initial_weights = params.weights / params.weights.sum()

    mu_m = (1 + params.mu_annual) ** (1 / 12) - 1
    cov_m = params.cov_annual / 12.0
    try:
        chol = np.linalg.cholesky(cov_m)
    except np.linalg.LinAlgError:
        cov_m = cov_m + np.eye(n_asset) * 1e-8
        chol = np.linalg.cholesky(cov_m)

    n = horizon_years * steps_per_year
    n_sim = n_simulations
    fi_step = (1 + fi_return) ** (1 / steps_per_year) - 1
    rebalance_at = rebalance_steps(rebalancing, horizon_years, steps_per_year)

    eq_pos = np.outer(np.full(n_sim, float(equity_value)), initial_weights)
    fi = np.full(n_sim, float(fixed_income_value))
    traj = np.zeros((n_sim, n))

    for t in range(n):
        z = rng.standard_normal((n_sim, n_asset))
        r_asset = mu_m + z @ chol.T
        eq_pos = eq_pos * (1 + r_asset)
        if contribution:
            eq_pos = eq_pos + contribution * initial_weights
        fi_r = fi_step + rng.normal(0, fi_vol / np.sqrt(steps_per_year), n_sim)
        fi = fi * (1 + fi_r)
        if t in rebalance_at:
            eq_tot = eq_pos.sum(axis=1, keepdims=True)
            eq_pos = eq_tot * initial_weights
        traj[:, t] = eq_pos.sum(axis=1) + fi
    return traj


def summarise(
    trajectories: np.ndarray,
    initial_value: float,
    contributed_capital: float,
    *,
    horizon_years: int,
) -> MonteCarloSummary:
    """Summary statistics of the final-value distribution, plus the loss
    probabilities.

    ``cagr`` divides by ``initial_value`` (the legacy's ``V0``), which in the
    legacy call site is the *total* portfolio value including cash, while the
    trajectories themselves start from equity + fixed income only (cash
    excluded). With cash present the CAGR is understated. This is a known
    legacy quirk and is reproduced as-is.
    """
    finals = trajectories[:, -1]
    percentiles = {p: float(np.percentile(finals, p)) for p in _PERCENTILES}
    cagr = (percentiles[50] / initial_value) ** (1 / horizon_years) - 1
    var5 = np.percentile(finals, 5)
    tail = finals[finals <= var5]
    cvar5 = float(tail.mean()) if len(tail) else float(var5)
    prob_below_capital = float((finals < contributed_capital).mean())
    prob_doubling = float((finals > 2 * initial_value).mean())
    return MonteCarloSummary(
        percentiles=percentiles,
        cagr=cagr,
        cvar5=cvar5,
        prob_below_capital=prob_below_capital,
        prob_doubling=prob_doubling,
    )
