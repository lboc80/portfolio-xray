"""Regression of the estimators shared across Phase 3: expected returns,
Ledoit-Wolf covariance, and the equity/fixed-income blend."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.models.blend import (
    FixedIncomePosition,
    aggregate_fixed_income,
    blend_with_fixed_income,
    bond_effect,
)
from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.models.expected_returns import shrunk_expected_returns
from portfolio_analyzer.prices.panel import estimation_panel


def to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        payload["data"], index=pd.to_datetime(payload["index"]), columns=payload["columns"]
    ).astype(float)


def to_matrix(payload: dict[str, Any]) -> pd.DataFrame:
    """A serialised DataFrame whose index is not a date (e.g. a covariance matrix)."""
    return pd.DataFrame(payload["data"], index=payload["index"], columns=payload["columns"]).astype(
        float
    )


def to_series(payload: dict[str, Any]) -> pd.Series:
    return pd.Series(payload["values"], index=payload["index"], dtype=float)


# --------------------------------------------------------------- regression
def test_mu_and_covariance_match_the_legacy_mean_variance(reference: dict[str, Any]) -> None:
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    assert freq == reference["prices"]["estimation_frequency"]

    mu = shrunk_expected_returns(
        weekly,
        freq,
        long_term_return=0.07,
        shrink_historical=0.60,
        shrink_anchor=0.40,
        floor=0.01,
        cap=0.10,
        discount=0.65,
        cash_like={"XEON.DE"},
        risk_free_rate=0.035,
    )
    expected_mu = to_series(reference["mean_variance"]["mu"])
    pd.testing.assert_series_equal(
        mu.sort_index(), expected_mu.sort_index(), check_names=False, atol=1e-9
    )

    cov = ledoit_wolf(weekly, freq)
    expected_cov = to_matrix(reference["mean_variance"]["cov"])
    np.testing.assert_allclose(
        cov.loc[expected_cov.index, expected_cov.columns].to_numpy(),
        expected_cov.to_numpy(),
        atol=1e-9,
    )


def test_cash_like_cap_only_applies_when_configured() -> None:
    idx = pd.bdate_range("2015-01-01", "2025-06-30", freq="W-FRI")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        {
            "RISKY": 100 * np.exp(np.cumsum(rng.normal(0.002, 0.02, len(idx)))),
            "CASH": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.0005, len(idx)))),
        },
        index=idx,
    )
    uncapped = shrunk_expected_returns(
        prices,
        52,
        long_term_return=0.07,
        shrink_historical=0.6,
        shrink_anchor=0.4,
        floor=0.01,
        cap=0.10,
        discount=0.65,
    )
    capped = shrunk_expected_returns(
        prices,
        52,
        long_term_return=0.07,
        shrink_historical=0.6,
        shrink_anchor=0.4,
        floor=0.01,
        cap=0.10,
        discount=0.65,
        cash_like={"CASH"},
        risk_free_rate=0.02,
    )
    assert uncapped["RISKY"] == capped["RISKY"]
    assert capped["CASH"] <= 0.02
    assert capped["CASH"] == min(uncapped["CASH"], 0.02)


def test_floor_and_cap_are_applied() -> None:
    idx = pd.bdate_range("2020-01-01", "2025-06-30", freq="W-FRI")
    prices = pd.DataFrame(
        {
            "CRASH": np.linspace(100, 10, len(idx)),  # deeply negative CAGR
            "MOON": np.linspace(10, 10000, len(idx)),  # huge positive CAGR
        },
        index=idx,
    )
    mu = shrunk_expected_returns(
        prices,
        52,
        long_term_return=0.07,
        shrink_historical=0.6,
        shrink_anchor=0.4,
        floor=0.01,
        cap=0.10,
        discount=1.0,
    )
    assert mu["CRASH"] == pytest.approx(0.01)
    assert mu["MOON"] == pytest.approx(0.10)


# --------------------------------------------------------------- blend
def test_blend_matches_the_legacy_mv_and_bl(reference: dict[str, Any]) -> None:
    ref_bonds = reference["fixed_income"]["bonds"]
    fi = [FixedIncomePosition(value=b["value"], ytm=b["ytm"], vol=b["vol"]) for b in ref_bonds]

    port = reference["portfolio"]
    total = port["total_value"]
    equity_share = sum(port["etf_values"].values()) / total

    for section in ("mean_variance", "black_litterman"):
        perf = reference[section]["performance"]
        result = blend_with_fixed_income(perf[0], perf[1], equity_share, fi, total, 0.035)
        expected = reference[section]["blend"]
        assert result.fixed_income_share == pytest.approx(expected["fixed_income_share"])
        assert result.fixed_income_return == pytest.approx(expected["fixed_income_return"])
        assert result.fixed_income_vol == pytest.approx(expected["fixed_income_vol"])
        assert result.cash_share == pytest.approx(expected["cash_share"])
        assert result.expected_return == pytest.approx(expected["expected_return"])
        assert result.expected_vol == pytest.approx(expected["expected_vol"])
        assert result.sharpe == pytest.approx(expected["sharpe"])


def test_bond_effect_matches_the_legacy_risk_decomposition(reference: dict[str, Any]) -> None:
    ref_bonds = reference["fixed_income"]["bonds"]
    fi = [FixedIncomePosition(value=b["value"], ytm=b["ytm"], vol=b["vol"]) for b in ref_bonds]
    port = reference["portfolio"]
    total = port["total_value"]
    equity_share = sum(port["etf_values"].values()) / total
    equity_vol = reference["risk"]["portfolio_vol"]

    result = bond_effect(equity_vol, equity_share, fi, total)
    expected = reference["risk"]["bond_effect"]
    assert result.equity_share == pytest.approx(expected["equity_share"])
    assert result.bond_share == pytest.approx(expected["bond_share"])
    assert result.bond_vol == pytest.approx(expected["bond_vol"])
    assert result.equity_vol == pytest.approx(expected["equity_vol"])
    assert result.total_vol == pytest.approx(expected["total_vol"])


def test_aggregate_and_blend_edge_cases() -> None:
    assert aggregate_fixed_income([]) == (0.0, 0.0, 0.0)
    only_one = [FixedIncomePosition(value=1000.0, ytm=0.03, vol=0.02)]
    assert aggregate_fixed_income(only_one) == (1000.0, pytest.approx(0.03), pytest.approx(0.02))

    no_fi = blend_with_fixed_income(0.08, 0.15, 1.0, [], 1000.0, 0.035)
    assert no_fi.fixed_income_share == 0.0 and no_fi.cash_share == 0.0
    assert no_fi.expected_return == pytest.approx(0.08) and no_fi.expected_vol == pytest.approx(
        0.15
    )

    zero_vol = blend_with_fixed_income(0.0, 0.0, 0.0, [], 0.0, 0.035)
    assert zero_vol.sharpe == 0.0  # guarded division by zero, like the legacy

    liquidity = blend_with_fixed_income(0.08, 0.15, 0.5, [], 1000.0, 0.035)
    assert liquidity.cash_share == pytest.approx(0.5)

    no_bonds_effect = bond_effect(0.15, 0.9, [], 1000.0)
    assert no_bonds_effect.bond_vol == 0.0 and no_bonds_effect.total_vol == pytest.approx(
        0.15 * 0.9
    )
