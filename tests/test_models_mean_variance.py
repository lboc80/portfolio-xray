"""Regression and unit tests for the constrained mean-variance optimiser
(legacy ``_ottimizza_con_fallback`` / ``_bl_ottimizza_mv``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.models.mean_variance import (
    bound_corners,
    optimise,
    optimise_net_of_tax,
)
from portfolio_analyzer.prices.panel import estimation_panel
from tests.reference_shapes import to_frame

# measured yield of XEON.DE in the reference run (reference["money_market_yields"])
CASH_YIELDS = {"XEON.DE": 0.01970003810747034}


# --------------------------------------------------------------- regression
def test_mean_variance_matches_the_legacy_reference(reference: dict[str, Any]) -> None:
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    assert freq == reference["prices"]["estimation_frequency"]

    bounds = {ticker: tuple(b) for ticker, b in reference["bounds"].items()}

    model_config = reference["meta"]["model_config"]
    result = optimise(
        weekly,
        bounds,
        freq,
        risk_free_rate=model_config["risk_free_rate"],
        long_term_return=model_config["long_term_return"],
        shrink_historical=model_config["mu_shrink_storico"],
        shrink_anchor=model_config["mu_shrink_ancora"],
        mu_floor=model_config["mu_floor"],
        mu_cap=model_config["mu_cap"],
        mu_discount=model_config["sconto_mu_frontiera"],
        cash_like_yields=CASH_YIELDS,
    )

    expected_weights = reference["mean_variance"]["weights"]
    assert result.weights == pytest.approx(expected_weights, abs=1e-6)

    expected_perf = reference["mean_variance"]["performance"]
    assert [result.expected_return, result.expected_vol, result.sharpe] == pytest.approx(
        expected_perf, rel=1e-6
    )

    assert "Max Sharpe" in result.method
    # v4.10 warns when the optimum sits on the bounds (here several do).
    ref_corners = reference["mean_variance"]["corners"]
    assert [c.split(" ")[0] for c in result.corners] == [c.split(" ")[0] for c in ref_corners]
    assert result.diagnostics.codes() == ["mv_on_constraints"]


def test_net_of_tax_matches_the_legacy_reference(reference: dict[str, Any]) -> None:
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    bounds = {ticker: tuple(b) for ticker, b in reference["bounds"].items()}
    cfg = reference["meta"]["model_config"]
    ref = reference["mean_variance"]["net_of_tax"]
    horizon = cfg["mv_orizzonte_costi_anni"]
    cost = {t: ref["tax_rates"][t] * ref["gain_per_euro"][t] / horizon for t in ref["tax_rates"]}

    result = optimise_net_of_tax(
        weekly,
        bounds,
        freq,
        current_weights=ref["current_weights"],
        tax_cost=cost,
        risk_aversion=cfg["bl_delta"],
        risk_free_rate=cfg["risk_free_rate"],
        long_term_return=cfg["long_term_return"],
        shrink_historical=cfg["mu_shrink_storico"],
        shrink_anchor=cfg["mu_shrink_ancora"],
        mu_floor=cfg["mu_floor"],
        mu_cap=cfg["mu_cap"],
        mu_discount=cfg["sconto_mu_frontiera"],
        cash_like_yields=CASH_YIELDS,
    )
    assert result.weights == pytest.approx(ref["weights"], abs=1e-5)
    assert [result.expected_return, result.expected_vol, result.sharpe] == pytest.approx(
        ref["performance"], rel=1e-4
    )


def test_bound_corners() -> None:
    bounds = {"A": (0.0, 0.5), "B": (0.1, 0.1), "C": (0.0, 1.0), "D": (0.2, 0.6)}
    weights = {"A": 0.5, "B": 0.1, "C": 0.2, "D": 0.2}
    got = bound_corners(weights, bounds, ["A", "B", "C", "D"])
    assert got == ["A at maximum (50%)", "D at minimum (20%)"]  # pinned B is never a corner


def test_mean_variance_weights_sum_to_one_and_respect_bounds(reference: dict[str, Any]) -> None:
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    bounds = {ticker: tuple(b) for ticker, b in reference["bounds"].items()}
    model_config = reference["meta"]["model_config"]

    result = optimise(
        weekly,
        bounds,
        freq,
        risk_free_rate=model_config["risk_free_rate"],
        long_term_return=model_config["long_term_return"],
        shrink_historical=model_config["mu_shrink_storico"],
        shrink_anchor=model_config["mu_shrink_ancora"],
        mu_floor=model_config["mu_floor"],
        mu_cap=model_config["mu_cap"],
        mu_discount=model_config["sconto_mu_frontiera"],
        cash_like_yields=CASH_YIELDS,
    )

    # ``clean_weights`` rounds to 5 decimals, and a pinned (w, w) money-market
    # bound is not a 5-decimal number: allow the rounding in both checks.
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-4)
    for ticker, weight in result.weights.items():
        lo, hi = bounds[ticker]
        assert lo - 1e-5 <= weight <= hi + 1e-5


# --------------------------------------------------------------- min-vol fallback
def _synthetic_panel(seed: int = 0, n: int = 300) -> pd.DataFrame:
    idx = pd.bdate_range("2015-01-02", periods=n, freq="W-FRI")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "A": 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n))),
            "B": 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.018, n))),
            "C": 100 * np.exp(np.cumsum(rng.normal(0.0009, 0.022, n))),
        },
        index=idx,
    )


def test_falls_back_to_min_volatility_when_infeasible() -> None:
    prices = _synthetic_panel()
    # Non-degenerate bounds (so the min-volatility solution is a genuine
    # interior point, not pinned): the fallback is triggered because
    # risk_free_rate (0.08) is set above the highest mu can possibly be
    # after floor/cap/discount (mu_cap * mu_discount = 0.10 * 0.65 = 0.065),
    # so max_sharpe is infeasible for the solver ("no asset beats rf"),
    # exactly the legacy docstring's stated trigger.
    bounds = {
        "A": (0.1, 0.6),
        "B": (0.1, 0.6),
        "C": (0.1, 0.6),
    }

    result = optimise(
        prices,
        bounds,
        52,
        risk_free_rate=0.08,
        long_term_return=0.07,
        shrink_historical=0.6,
        shrink_anchor=0.4,
        mu_floor=0.01,
        mu_cap=0.10,
        mu_discount=0.65,
    )

    assert result.diagnostics.has("mv_fallback_min_volatility")
    assert "Minimum Variance" in result.method
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-6)
    for ticker, weight in result.weights.items():
        lo, hi = bounds[ticker]
        assert lo - 1e-6 <= weight <= hi + 1e-6


# --------------------------------------------------------------- cash-like cap
def test_cash_like_yield_replaces_the_estimated_mu() -> None:
    prices = _synthetic_panel()
    prices = prices.rename(columns={"C": "CASH"})
    bounds = {"A": (0.0, 1.0), "B": (0.0, 1.0), "CASH": (0.0, 1.0)}
    kwargs: dict[str, Any] = {
        "risk_free_rate": 0.02,
        "long_term_return": 0.07,
        "shrink_historical": 0.6,
        "shrink_anchor": 0.4,
        "mu_floor": 0.01,
        "mu_cap": 0.10,
        "mu_discount": 0.65,
    }

    plain = optimise(prices, bounds, 52, **kwargs)
    measured = optimise(prices, bounds, 52, cash_like_yields={"CASH": 0.0123}, **kwargs)

    assert plain.mu["CASH"] != pytest.approx(0.0123)  # meaningful only if this holds
    assert measured.mu["CASH"] == pytest.approx(0.0123)
    assert measured.mu["A"] == pytest.approx(plain.mu["A"])
    assert measured.mu["B"] == pytest.approx(plain.mu["B"])
