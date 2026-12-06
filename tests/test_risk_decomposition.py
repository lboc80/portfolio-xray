"""Regression of the risk decomposition, drawdown and rolling-metrics units
against the reference numbers (risk contributions, diversification metrics,
drawdown, rolling metrics and tail risk).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.prices.panel import estimation_panel
from portfolio_analyzer.risk.decomposition import decompose, diversification_metrics
from portfolio_analyzer.risk.drawdown import analyse_panel, max_drawdown
from portfolio_analyzer.risk.rolling import rolling_metrics
from portfolio_analyzer.risk.tail import cvar_historic, cvar_parametric


def to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        payload["data"], index=pd.to_datetime(payload["index"]), columns=payload["columns"]
    ).astype(float)


# --------------------------------------------------------------- regression
def test_decomposition_and_diversification_match_the_legacy(
    reference: dict[str, Any], by_ticker: Any
) -> None:
    full_panel = to_frame(reference["prices"]["full_panel"])

    # reference["portfolio"]["etf_values"] is already ticker-keyed (inspected
    # directly in tests/fixtures/reference.json); routed through `by_ticker`
    # anyway per the mission instructions -- it is a no-op here since the
    # keys are not ISINs, but it also covers an ISIN-keyed source.
    values: dict[str, float] = by_ticker(reference["portfolio"]["etf_values"])

    # The reference covariance: weekly resample, then Ledoit-Wolf, on the
    # *full*, un-cut price panel (no year limit), not the 10y-cut model panel
    # used elsewhere.
    weekly, freq = estimation_panel(full_panel, weekly=True)
    cov = ledoit_wolf(weekly, freq)

    df, portfolio_vol, weights, asset_vols = decompose(cov, values)
    diversification = diversification_metrics(df, weights, asset_vols, portfolio_vol)

    ref_decomp = reference["risk"]["decomposition"]
    expected_df = pd.DataFrame(ref_decomp["data"], columns=ref_decomp["columns"])

    got = df.sort_values("Ticker").reset_index(drop=True)
    expected = expected_df.sort_values("Ticker").reset_index(drop=True)
    assert list(got["Ticker"]) == list(expected["Ticker"])
    # The reference run's Italian column names, mapped to the English ones.
    columns = {
        "Weight": "Peso_cap",
        "Standalone_vol": "Vol_singola",
        "MCTR": "MCTR",
        "CCTR": "CCTR",
        "Risk_share": "Pct_rischio",
        "Ratio": "Ratio",
    }
    for col, ref_col in columns.items():
        np.testing.assert_allclose(
            got[col].to_numpy(dtype=float), expected[ref_col].to_numpy(dtype=float), rtol=1e-9
        )

    assert portfolio_vol == pytest.approx(reference["risk"]["portfolio_vol"], rel=1e-9)

    ref_div = reference["risk"]["diversification"]
    assert diversification["div_ratio"] == pytest.approx(ref_div["div_ratio"], rel=1e-6)
    assert diversification["enb"] == pytest.approx(ref_div["enb"], rel=1e-6)
    assert diversification["n_asset"] == pytest.approx(ref_div["n_asset"], rel=1e-6)


def test_drawdown_and_rolling_match_the_legacy(reference: dict[str, Any], by_ticker: Any) -> None:
    full_panel = to_frame(reference["prices"]["full_panel"])
    values: dict[str, float] = by_ticker(reference["portfolio"]["etf_values"])

    per_asset, portfolio, port_val = analyse_panel(full_panel, values)

    ref_asset = reference["risk"]["drawdown_by_asset"]
    expected_asset = pd.DataFrame(ref_asset["data"], columns=ref_asset["columns"])
    # The fixture is a direct dump of the legacy `_rd_drawdown_analysis` table,
    # so its columns are still the legacy Italian names; the port renames them.
    expected_asset = expected_asset.rename(
        columns={
            "dd_corrente": "current_dd",
            "recupero_obs": "recovery_obs",
            "recuperato": "recovered",
            "ret_tot": "total_return",
            "rec_factor": "recovery_factor",
        }
    )
    got_asset = per_asset.sort_values("Ticker").reset_index(drop=True)
    expected_asset = expected_asset.sort_values("Ticker").reset_index(drop=True)
    assert list(got_asset["Ticker"]) == list(expected_asset["Ticker"])
    for col in ("max_dd", "current_dd", "total_return", "recovery_factor"):
        np.testing.assert_allclose(
            got_asset[col].to_numpy(dtype=float),
            expected_asset[col].to_numpy(dtype=float),
            rtol=1e-6,
        )
    assert list(got_asset["recovery_obs"]) == list(expected_asset["recovery_obs"])
    assert list(got_asset["recovered"]) == list(expected_asset["recovered"])

    ref_port = reference["risk"]["drawdown_portfolio"]
    assert portfolio.max_dd == pytest.approx(ref_port["max_dd"], rel=1e-6)
    assert portfolio.current_dd == pytest.approx(ref_port["dd_corrente"], rel=1e-6)
    assert portfolio.recovery_obs == ref_port["recupero_obs"]
    assert portfolio.recovered == ref_port["recuperato"]
    assert portfolio.total_return == pytest.approx(ref_port["ret_tot"], rel=1e-6)
    assert portfolio.recovery_factor == pytest.approx(ref_port["rec_factor"], rel=1e-6)

    windows, _daily_returns = rolling_metrics(port_val, [12, 36, 60], 0.035)
    ref_rolling = reference["risk"]["rolling"]
    for m in (12, 36, 60):
        ref_window = ref_rolling[str(m)]
        got_window = windows[m]
        if ref_window is None:
            assert got_window is None
            continue
        assert got_window is not None
        assert got_window.last_return == pytest.approx(ref_window["ret_ultimo"], rel=1e-6)
        assert got_window.mean_return == pytest.approx(ref_window["ret_medio"], rel=1e-6)
        assert got_window.last_vol == pytest.approx(ref_window["vol_ultima"], rel=1e-6)
        assert got_window.mean_vol == pytest.approx(ref_window["vol_media"], rel=1e-6)
        assert got_window.last_sharpe == pytest.approx(ref_window["sharpe_ultimo"], rel=1e-6)
        assert got_window.mean_sharpe == pytest.approx(ref_window["sharpe_medio"], rel=1e-6)


# --------------------------------------------------------------- edge cases
def test_max_drawdown_edge_cases() -> None:
    empty = pd.Series([], dtype=float)
    result = max_drawdown(empty)
    assert (result.max_dd, result.current_dd, result.recovery_obs, result.recovered) == (
        0.0,
        0.0,
        None,
        True,
    )

    one_point = pd.Series([100.0])
    result = max_drawdown(one_point)
    assert (result.max_dd, result.current_dd, result.recovery_obs, result.recovered) == (
        0.0,
        0.0,
        None,
        True,
    )

    # Monotonic decline: never recovers.
    decline = pd.Series([100.0, 90.0, 80.0, 70.0, 60.0])
    result = max_drawdown(decline)
    assert result.max_dd == pytest.approx(-0.4)
    assert result.current_dd == pytest.approx(-0.4)
    assert result.recovery_obs is None
    assert result.recovered is False

    # V-shaped recovery: drop then full recovery a few observations later.
    # Trough (lowest cummax-relative value) is at position 2 (price 70,
    # cummax 100); the price first closes back at/above 100 at position 4
    # (price 105), so recovery_obs = 4 - 2 = 2.
    v_shape = pd.Series([100.0, 80.0, 70.0, 90.0, 105.0])
    result = max_drawdown(v_shape)
    assert result.max_dd == pytest.approx(-0.30)
    assert result.recovered is True
    assert result.recovery_obs == 2

    # Immediate recovery: the very next observation already exceeds the peak.
    immediate = pd.Series([100.0, 95.0, 101.0])
    result = max_drawdown(immediate)
    assert result.max_dd == pytest.approx(-0.05)
    assert result.recovered is True
    assert result.recovery_obs == 1

    # Flat series: zero drawdown throughout.
    flat = pd.Series([50.0, 50.0, 50.0, 50.0])
    result = max_drawdown(flat)
    assert result.max_dd == pytest.approx(0.0)
    assert result.current_dd == pytest.approx(0.0)
    assert result.recovered is True
    assert result.recovery_obs == 0


def test_cvar_historic_edge_cases() -> None:
    assert cvar_historic(pd.Series([], dtype=float)) == (0.0, 0.0)
    assert cvar_historic(np.array([np.nan, np.nan])) == (0.0, 0.0)

    rets = pd.Series([-0.10, -0.05, -0.02, 0.0, 0.01, 0.02, 0.03, 0.05, np.nan])
    var, cvar = cvar_historic(rets, alpha=0.25)
    assert var <= 0
    assert cvar <= var  # CVaR is the average of the tail beyond VaR, hence <= VaR


def test_cvar_parametric_matches_formula() -> None:
    from scipy.stats import norm

    mu, sigma, alpha = 0.08, 0.15, 0.05
    var, cvar = cvar_parametric(mu, sigma, alpha)
    z = norm.ppf(alpha)
    phi = norm.pdf(z)
    assert var == pytest.approx(mu + sigma * z)
    assert cvar == pytest.approx(mu - sigma * phi / alpha)
