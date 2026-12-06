"""Regression of the Black-Litterman prior, views and posterior optimisation
against the legacy ``_bl_ottimizza`` reference numbers."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest

from portfolio_analyzer.models.black_litterman import ResolvedView, optimise
from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.prices.panel import estimation_panel
from tests.reference_shapes import to_frame, to_series


def _resolved_views(raw_views: list[dict[str, Any]]) -> list[ResolvedView]:
    """Turn the legacy-shaped view dicts in ``reference.json`` into
    ``ResolvedView`` (the caller's responsibility per the module docstring;
    tests do it directly since there is no config-loading involved here)."""
    views = []
    for v in raw_views:
        asset = v["asset"]
        assets = tuple(asset) if isinstance(asset, list) else (asset,)
        views.append(
            ResolvedView(assets=assets, expected_return=v["rendimento"], confidence=v["confidenza"])
        )
    return views


def test_black_litterman_matches_the_legacy_reference(reference: dict[str, Any]) -> None:
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    tickers = list(weekly.columns)

    bounds = {t: tuple(v) for t, v in reference["bounds"].items()}
    bl_ref = reference["black_litterman"]

    # current_values in the fixture is already ticker-keyed (inspected via
    # tests/fixtures/reference.json directly: a plain {ticker: eur} dict, not
    # a serialised pandas object), so no re-keying is needed.
    current_values: dict[str, float] = bl_ref["current_values"]
    assert set(current_values) == set(tickers)

    views = _resolved_views(bl_ref["views"])

    result = optimise(
        weekly,
        bounds,
        current_values,
        views,
        freq,
        delta=2.5,
        prior_rf=0.035,
        risk_free_rate=0.035,
        prior_mode="portfolio",
        benchmark=None,
        omega_method="canonical",
    )

    expected_weights = bl_ref["weights"]
    for t in tickers:
        assert result.weights[t] == pytest.approx(expected_weights[t], abs=1e-6)

    expected_perf = bl_ref["performance"]
    assert result.expected_return == pytest.approx(expected_perf[0], rel=1e-6)
    assert result.expected_vol == pytest.approx(expected_perf[1], rel=1e-6)
    assert result.sharpe == pytest.approx(expected_perf[2], rel=1e-6)

    expected_mu_bl = to_series(bl_ref["mu_bl"])
    pd.testing.assert_series_equal(
        result.mu_bl.sort_index(), expected_mu_bl.sort_index(), check_names=False, atol=1e-9
    )

    expected_pi = to_series(bl_ref["pi"])
    pd.testing.assert_series_equal(
        result.pi.sort_index(), expected_pi.sort_index(), check_names=False, atol=1e-9
    )

    expected_prior = to_series(bl_ref["prior_weights"])
    pd.testing.assert_series_equal(
        result.prior_weights.sort_index(), expected_prior.sort_index(), check_names=False, atol=1e-9
    )

    assert result.max_deviation_from_prior == pytest.approx(bl_ref["max_deviation_from_prior"])

    # One view in the fixture: check the diagnostics row it produced.
    assert len(result.view_diagnostics) == 1
    ref_diag = bl_ref["diagnostics"][0]
    diag = result.view_diagnostics[0]
    assert diag.shift == pytest.approx(ref_diag["spostamento"], rel=1e-6)
    assert diag.omega == pytest.approx(ref_diag["omega"], rel=1e-6)
    assert diag.tau_var == pytest.approx(ref_diag["tau_var"], rel=1e-6)

    # The legacy prints "View quasi INERTI" for this view (shift < 5%); the
    # port records the same set of labels as a single aggregated diagnostic.
    inert_diag = next(d for d in result.diagnostics if d.code == "bl_view_shift_negligible")
    assert inert_diag.context["views"] == bl_ref["inert_views"]


def test_black_litterman_with_no_views_skips_the_pypfopt_model(reference: dict[str, Any]) -> None:
    """Legacy bug fixed in the port (see module docstring and the mission
    NOTES): with zero views, pypfopt 1.6.0's ``BlackLittermanModel(S, pi=pi)``
    raises ``TypeError: Q must be an array or dataframe``. The port takes the
    mathematically-equivalent shortcut (posterior == prior) instead. Not
    exercised by ``reference.json`` (the fixture scenario always has one
    view), so this is a same-module test rather than a fixture regression."""
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    tickers = list(weekly.columns)

    bounds = {t: tuple(v) for t, v in reference["bounds"].items()}
    current_values: dict[str, float] = reference["black_litterman"]["current_values"]

    result = optimise(
        weekly,
        bounds,
        current_values,
        [],
        freq,
        delta=2.5,
        prior_rf=0.035,
        risk_free_rate=0.035,
        prior_mode="portfolio",
        benchmark=None,
        omega_method="canonical",
    )

    assert result.view_diagnostics == []
    pd.testing.assert_series_equal(result.mu_bl, result.pi)

    expected_cov = ledoit_wolf(weekly, freq)
    pd.testing.assert_frame_equal(result.cov_bl, expected_cov, check_exact=False, atol=1e-12)

    # Sanity: the optimisation itself still runs to completion.
    assert set(result.weights) == set(tickers)
    assert math.isfinite(result.expected_return)
    assert math.isfinite(result.expected_vol)
    assert math.isfinite(result.sharpe)
