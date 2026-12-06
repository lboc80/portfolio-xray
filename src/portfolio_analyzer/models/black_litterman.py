"""Black-Litterman prior, views and posterior optimisation.

Ports four legacy functions (``_bl_costruisci_matrici``, ``_bl_pesi_prior``,
``_bl_ottimizza`` and the logic half of ``_bl_stampa_diagnostica``): the
canonical / Idzorek view matrices, the prior weights (portfolio weights or a
CAPM 100%-benchmark prior), the posterior optimisation with the same
max-Sharpe / minimum-volatility fallback as ``models.mean_variance``, and the
per-view "how much did the posterior actually move" diagnostics.

The legacy keys a view by a dict with an Italian ``tipo`` key
(``"assoluta"``/``"relativa"``); the port replaces it with a small typed
:class:`ResolvedView`. Turning ``config.models.ViewConfig`` into
``ResolvedView`` (validating the asset(s) against the instrument universe and
dropping views whose asset is absent, as the legacy does while printing
"View saltata (asset assente)") is the caller's responsibility, not this
module's: by the time a sequence of :class:`ResolvedView` reaches
:func:`build_view_matrices` / :func:`optimise`, every view is assumed valid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pypfopt import black_litterman as _pypfopt_bl
from pypfopt.black_litterman import BlackLittermanModel
from pypfopt.efficient_frontier import EfficientFrontier

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.models.covariance import ledoit_wolf

__all__ = [
    "BlackLittermanResult",
    "ResolvedView",
    "ViewDiagnostic",
    "build_view_matrices",
    "optimise",
    "prior_weights",
]


@dataclass(frozen=True)
class ResolvedView:
    """One Black-Litterman view, already resolved to price-panel tickers.

    Absolute view (``len(assets) == 1``): ``assets[0]`` is expected to return
    ``expected_return`` annually. Relative view (``len(assets) == 2``):
    ``assets[0]`` (long) is expected to outperform ``assets[1]`` (short) by
    ``expected_return``.
    """

    assets: tuple[str] | tuple[str, str]
    expected_return: float
    confidence: float

    @property
    def is_relative(self) -> bool:
        return len(self.assets) == 2

    @property
    def label(self) -> str:
        """Display label matching the legacy diagnostics table (``long-short``
        for a relative view, the asset name for an absolute one)."""
        if len(self.assets) == 2:
            long, short = self.assets
            return f"{long}-{short}"
        return self.assets[0]


@dataclass(frozen=True)
class ViewDiagnostic:
    """Prior -> posterior shift of one view (legacy ``_bl_stampa_diagnostica``
    row, minus the printing)."""

    view: ResolvedView
    prior: float
    post: float
    q: float
    shift: float
    """``(post - prior) / (q - prior)``; ``nan`` when ``q == prior``."""
    omega: float
    tau_var: float


@dataclass(frozen=True)
class BlackLittermanResult:
    weights: dict[str, float]
    expected_return: float
    expected_vol: float
    sharpe: float
    method: str
    mu_bl: pd.Series
    pi: pd.Series
    cov_bl: pd.DataFrame
    """Posterior covariance (legacy ``S_bl``); not part of the mission's
    minimal field list but exposed since it is already computed and lets
    callers/tests check it directly instead of only through the optimiser
    output."""
    prior_weights: pd.Series
    prior_description: str
    view_diagnostics: list[ViewDiagnostic]
    max_deviation_from_prior: float
    diagnostics: Diagnostics


def build_view_matrices(
    views: Sequence[ResolvedView], tickers: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Build the ``(P, Q, Omega, confidences)`` view matrices (legacy
    ``_bl_costruisci_matrici``).

    ``Omega`` is the canonical diagonal ``(1-c)/c`` per view; it is only used
    by the caller when ``omega_method == "canonical"`` (Idzorek's method
    computes its own Omega from ``confidences`` inside
    ``pypfopt.BlackLittermanModel``).
    """
    n = len(tickers)
    index = {t: i for i, t in enumerate(tickers)}
    p_rows: list[np.ndarray] = []
    q_values: list[float] = []
    omega_diag: list[float] = []
    confidences: list[float] = []
    for view in views:
        row = np.zeros(n)
        if len(view.assets) == 2:
            long, short = view.assets
            row[index[long]] = 1.0
            row[index[short]] = -1.0
        else:
            row[index[view.assets[0]]] = 1.0
        p_rows.append(row)
        q_values.append(view.expected_return)
        confidence = min(max(view.confidence, 1e-6), 1.0)
        confidences.append(confidence)
        omega_diag.append((1.0 - confidence) / confidence)
    return np.array(p_rows), np.array(q_values), np.diag(omega_diag), confidences


def prior_weights(
    tickers: Sequence[str],
    current_values: Mapping[str, float],
    benchmark: str | None = None,
) -> tuple[pd.Series, str]:
    """Prior weights per ``model.black_litterman.prior`` (legacy
    ``_bl_pesi_prior``).

    If ``benchmark`` is given and present in ``tickers``, the prior is 100% on
    the benchmark (CAPM equilibrium); otherwise it is the current market-value
    weights. Unlike the legacy, this pure function does not warn when
    ``benchmark`` is configured but absent from ``tickers`` -- the caller
    already validates the benchmark against the whole instrument universe --
    it simply falls back to the portfolio weights silently.
    """
    if benchmark is not None and benchmark in tickers:
        weights = pd.Series(0.0, index=list(tickers))
        weights[benchmark] = 1.0
        return weights, f"CAPM (market equilibrium = 100% {benchmark})"
    values = np.array([current_values[t] for t in tickers], dtype=float)
    return pd.Series(values / values.sum(), index=list(tickers)), "current portfolio weights"


def _optimise_with_fallback(
    mu: pd.Series,
    cov: pd.DataFrame,
    weight_bounds: list[tuple[float, float]],
    risk_free_rate: float,
    diagnostics: Diagnostics,
) -> tuple[dict[str, float], tuple[float, float, float], str]:
    """Max-Sharpe with a minimum-volatility fallback (legacy
    ``_ottimizza_con_fallback``, specialised to the Black-Litterman call site
    -- see ``models.mean_variance.optimise`` for the mean-variance one; both
    are small copies of the same ~15-line pattern, matching the legacy having
    one shared helper used by two near-identical call sites)."""
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=weight_bounds)
        ef.max_sharpe(risk_free_rate=risk_free_rate)
        method = f"Black-Litterman Max Sharpe (rf {risk_free_rate:.1%})"
    except Exception as exc:
        diagnostics.warn(
            "mv_fallback_min_volatility",
            f"Max Sharpe failed ({exc}). Falling back to minimum volatility.",
            exception=str(exc),
        )
        ef = EfficientFrontier(mu, cov, weight_bounds=weight_bounds)
        ef.min_volatility()
        method = "Black-Litterman Minimum Variance"
    weights: dict[str, float] = dict(ef.clean_weights())
    performance: tuple[float, float, float] = ef.portfolio_performance(
        verbose=False, risk_free_rate=risk_free_rate
    )
    return weights, performance, method


def optimise(
    prices: pd.DataFrame,
    bounds: Mapping[str, tuple[float, float]],
    current_values: Mapping[str, float],
    views: Sequence[ResolvedView],
    frequency: int,
    *,
    delta: float,
    prior_rf: float,
    risk_free_rate: float,
    prior_mode: Literal["portfolio", "capm"],
    benchmark: str | None,
    omega_method: Literal["canonical", "idzorek"],
) -> BlackLittermanResult:
    """Black-Litterman posterior and constrained optimisation (legacy
    ``_bl_ottimizza``).

    With no views, the posterior mathematically equals the prior, so this
    skips instantiating ``pypfopt.BlackLittermanModel`` entirely (with the
    installed pypfopt 1.6.0, ``BlackLittermanModel(S, pi=pi)`` with no ``Q``/
    ``P`` raises ``TypeError: Q must be an array or dataframe`` -- a bug in
    the original legacy script's empty-views branch, fixed in the port by
    taking the mathematically-equivalent shortcut instead of instantiating
    the model).
    """
    tickers = list(prices.columns)
    cov = ledoit_wolf(prices, frequency)
    w_prior, prior_description = prior_weights(
        tickers, current_values, benchmark if prior_mode == "capm" else None
    )
    pi: pd.Series = _pypfopt_bl.market_implied_prior_returns(
        w_prior, delta, cov, risk_free_rate=prior_rf
    )

    diagnostics = Diagnostics()
    view_diagnostics: list[ViewDiagnostic] = []

    if views:
        p_matrix, q_values, omega_canonical, confidences = build_view_matrices(views, tickers)
        if omega_method == "idzorek":
            bl = BlackLittermanModel(
                cov,
                pi=pi,
                Q=q_values,
                P=p_matrix,
                omega="idzorek",
                view_confidences=confidences,
            )
        else:
            bl = BlackLittermanModel(cov, pi=pi, Q=q_values, P=p_matrix, omega=omega_canonical)
        mu_bl = bl.bl_returns()

        tau_cov = bl.tau * cov.values
        for k, view in enumerate(views):
            row = p_matrix[k]
            prior_k = float(row @ pi.values)
            post_k = float(row @ mu_bl.values)
            gap = q_values[k] - prior_k
            shift = (post_k - prior_k) / gap if abs(gap) > 1e-9 else float("nan")
            view_diagnostics.append(
                ViewDiagnostic(
                    view=view,
                    prior=prior_k,
                    post=post_k,
                    q=float(q_values[k]),
                    shift=shift,
                    omega=float(bl.omega[k, k]),
                    tau_var=float(row @ tau_cov @ row),
                )
            )
        cov_bl: pd.DataFrame = bl.bl_cov()
    else:
        mu_bl = pi
        cov_bl = cov

    inert = [
        d.view.label for d in view_diagnostics if not math.isnan(d.shift) and abs(d.shift) < 0.05
    ]
    if inert:
        diagnostics.info(
            "bl_view_shift_negligible",
            f"Views nearly inert (shift < 5%): {', '.join(inert)}.",
            views=inert,
        )

    weight_bounds = [bounds[t] for t in tickers]
    weights, (expected_return, expected_vol, sharpe), method = _optimise_with_fallback(
        mu_bl, cov_bl, weight_bounds, risk_free_rate, diagnostics
    )

    max_deviation_from_prior = max(abs(weights.get(t, 0.0) - w_prior.get(t, 0.0)) for t in tickers)

    return BlackLittermanResult(
        weights=weights,
        expected_return=expected_return,
        expected_vol=expected_vol,
        sharpe=sharpe,
        method=method,
        mu_bl=mu_bl,
        pi=pi,
        cov_bl=cov_bl,
        prior_weights=w_prior,
        prior_description=prior_description,
        view_diagnostics=view_diagnostics,
        max_deviation_from_prior=max_deviation_from_prior,
        diagnostics=diagnostics,
    )
