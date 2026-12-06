"""Regression of the efficient frontier (random cloud, true frontier, and
what-if scenarios) against the legacy ``run_efficient_frontier`` reference
numbers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from portfolio_analyzer.config.models import FrontierScenario
from portfolio_analyzer.models.frontier import (
    apply_scenario,
    bound_violations,
    efficient_return_point,
    generate_scenarios,
    max_feasible_return,
    min_volatility_point,
    optimal_points,
    parameters,
    portfolio_metrics,
    random_cloud,
)
from portfolio_analyzer.portfolio.tax import sale_tax
from portfolio_analyzer.prices.panel import estimation_panel
from tests.reference_shapes import to_frame

SHRINK_KWARGS: dict[str, Any] = {
    "long_term_return": 0.07,
    "shrink_historical": 0.60,
    "shrink_anchor": 0.40,
    "floor": 0.01,
    "cap": 0.10,
    "discount": 0.65,
    "cash_like_yields": {"XEON.DE": 0.01970003810747034},  # reference["money_market_yields"]
}
RISK_FREE_RATE = 0.035


def _weekly_panel_and_bounds(
    reference: dict[str, Any],
) -> tuple[Any, int, list[str], dict[str, tuple[float, float]]]:
    panel = to_frame(reference["prices"]["model_panel_10y"])
    weekly, freq = estimation_panel(panel, weekly=True)
    tickers = list(weekly.columns)
    bounds = {t: tuple(v) for t, v in reference["bounds"].items()}
    return weekly, freq, tickers, bounds


def test_frontier_matches_the_legacy_reference(reference: dict[str, Any]) -> None:
    weekly, freq, tickers, bounds = _weekly_panel_and_bounds(reference)
    fr_ref = reference["frontier"]

    # [1/3] parameters, same estimator as mean-variance.
    mu, cov = parameters(weekly, freq, **SHRINK_KWARGS)

    # [2/3] random cloud. Verified directly (see final report): numpy's
    # default_rng(42).dirichlet is bit-for-bit reproducible in this venv, so
    # the comparison is exact, not the fallback statistical check the mission
    # allows for in case numpy's RNG algorithm had changed.
    cloud = random_cloud(
        tickers, mu, cov, n_portfolios=100_000, seed=42, risk_free_rate=RISK_FREE_RATE
    )
    assert cloud.shape == (3, 100_000)
    ref_cloud = fr_ref["cloud"]
    assert cloud.shape[1] == ref_cloud["n"]
    np.testing.assert_allclose(cloud.mean(axis=1), ref_cloud["mean"], rtol=1e-9)
    np.testing.assert_allclose(cloud.std(axis=1), ref_cloud["std"], rtol=1e-9)
    np.testing.assert_allclose(cloud.min(axis=1), ref_cloud["min"], rtol=1e-9)
    np.testing.assert_allclose(cloud.max(axis=1), ref_cloud["max"], rtol=1e-9)
    np.testing.assert_allclose(cloud[:, : len(ref_cloud["head"][0])], ref_cloud["head"], rtol=1e-9)

    # Current (unoptimised) portfolio metrics, from the fixture's own weights.
    current_weights = np.array(fr_ref["current"]["weights"], dtype=float)
    ret, vol, sharpe = portfolio_metrics(current_weights, mu, cov, RISK_FREE_RATE)
    assert ret == pytest.approx(fr_ref["current"]["ret"], rel=1e-6)
    assert vol == pytest.approx(fr_ref["current"]["vol"], rel=1e-6)
    assert sharpe == pytest.approx(fr_ref["current"]["sharpe"], rel=1e-6)

    # [3/3] optimal points: min-vol, max-Sharpe, true frontier.
    bounds_list = [bounds[t] for t in tickers]
    points = optimal_points(mu, cov, bounds_list, RISK_FREE_RATE, n_frontier_points=40)

    assert points.min_vol is not None
    assert points.min_vol.ret == pytest.approx(fr_ref["min_vol"]["ret"], rel=1e-6)
    assert points.min_vol.vol == pytest.approx(fr_ref["min_vol"]["vol"], rel=1e-6)
    assert points.min_vol.sharpe == pytest.approx(fr_ref["min_vol"]["sharpe"], rel=1e-6)
    for t in tickers:
        assert points.min_vol.weights[t] == pytest.approx(fr_ref["min_vol"]["weights"][t], abs=1e-6)

    assert points.max_sharpe is not None
    assert points.max_sharpe.ret == pytest.approx(fr_ref["max_sharpe"]["ret"], rel=1e-6)
    assert points.max_sharpe.vol == pytest.approx(fr_ref["max_sharpe"]["vol"], rel=1e-6)
    assert points.max_sharpe.sharpe == pytest.approx(fr_ref["max_sharpe"]["sharpe"], rel=1e-6)
    for t in tickers:
        assert points.max_sharpe.weights[t] == pytest.approx(
            fr_ref["max_sharpe"]["weights"][t], abs=1e-6
        )

    assert points.max_feasible_return == pytest.approx(fr_ref["max_feasible_return"], rel=1e-9)
    assert max_feasible_return(mu.to_numpy(), bounds_list) == pytest.approx(
        fr_ref["max_feasible_return"], rel=1e-9
    )

    ref_frontier_vol, ref_frontier_ret = fr_ref["frontier_points"]
    assert len(points.frontier_vol) == len(points.frontier_ret) == len(ref_frontier_vol)
    np.testing.assert_allclose(points.frontier_vol, ref_frontier_vol, rtol=1e-6)
    np.testing.assert_allclose(points.frontier_ret, ref_frontier_ret, rtol=1e-6)

    assert points.diagnostics == []


def test_frontier_scenarios_match_the_legacy_reference(
    reference: dict[str, Any], example_config: Any, by_ticker: Any
) -> None:
    weekly, freq, tickers, bounds = _weekly_panel_and_bounds(reference)
    fr_ref = reference["frontier"]
    mu, cov = parameters(weekly, freq, **SHRINK_KWARGS)

    etf_values: dict[str, float] = by_ticker(reference["portfolio"]["etf_values"])
    legacy_config = reference["legacy_config"]
    cash_like = {t for t in etf_values if t in reference["money_market_yields"]}

    current_weights = np.array(fr_ref["current"]["weights"], dtype=float)
    _, _, current_sharpe = portfolio_metrics(current_weights, mu, cov, RISK_FREE_RATE)

    # v4.9+: generated from the portfolio, then the hand-written extras.
    generated = generate_scenarios(etf_values, legacy_config["EF_NUCLEO"], cash_like)
    scenario_cfgs = generated + list(example_config.scenarios.frontier)
    ref_scenarios = fr_ref["scenarios"]
    assert len(scenario_cfgs) == len(ref_scenarios)

    tax_info = reference["mean_variance"]["net_of_tax"]
    for cfg, ref_scenario in zip(scenario_cfgs, ref_scenarios, strict=True):
        new_values, info = apply_scenario(cfg, etf_values)

        if "skipped" in ref_scenario:
            assert new_values is None
            # Same missing ticker(s) reported, English vs Italian wording aside.
            missing = ref_scenario["skipped"].split(":", 1)[1].strip()
            for ticker in (t.strip() for t in missing.split(",")):
                assert ticker in info
            continue

        assert new_values is not None
        for t in tickers:
            assert new_values[t] == pytest.approx(ref_scenario["values"][t], rel=1e-9)

        weights = np.array([new_values[t] for t in tickers], dtype=float)
        weights = weights / weights.sum()
        np.testing.assert_allclose(weights, ref_scenario["weights"], rtol=1e-6)

        ret, vol, sharpe = portfolio_metrics(weights, mu, cov, RISK_FREE_RATE)
        assert ret == pytest.approx(ref_scenario["ret"], rel=1e-6)
        assert vol == pytest.approx(ref_scenario["vol"], rel=1e-6)
        assert sharpe == pytest.approx(ref_scenario["sharpe"], rel=1e-6)
        assert (sharpe - current_sharpe) == pytest.approx(ref_scenario["delta_sharpe"], rel=1e-6)

        # Tax on the realised gains, and the out-of-bounds flag.
        tax = sum(
            sale_tax(
                etf_values[t] - new_values[t],
                tax_info["gain_per_euro"][t],
                tax_info["tax_rates"][t],
            )
            for t in tickers
            if new_values[t] < etf_values[t] - 0.01
        )
        assert tax == pytest.approx(ref_scenario["tax"], rel=1e-9, abs=1e-9)
        violations = bound_violations(tickers, weights, bounds)
        assert bool(violations) == ref_scenario["out_of_bounds"]
        assert len(violations) == len(ref_scenario["violations"])


def test_generated_scenarios_shape() -> None:
    values = {"EUNL.DE": 50.0, "SXR8.DE": 20.0, "AAA.DE": 15.0, "BBB.DE": 10.0, "XEON.DE": 5.0}
    got = generate_scenarios(values, ["EUNL.DE", "SXR8.DE"], {"XEON.DE"})
    assert [s.name for s in got] == [
        "Sell AAA -> EUNL",
        "Sell BBB -> EUNL",
        "All satellites -> EUNL",
        "All satellites -> SXR8",
        "SXR8 -> EUNL (duplicates)",
    ]
    assert got[2].sell == {"AAA.DE": "all", "BBB.DE": "all"}  # money market never moved
    assert generate_scenarios(values, ["ZZZ.DE"], {"XEON.DE"}) == []
    # one satellite: no "All satellites" scenarios
    one = generate_scenarios({"EUNL.DE": 1.0, "AAA.DE": 1.0}, ["EUNL.DE"])
    assert [s.name for s in one] == ["Sell AAA -> EUNL"]


def test_selling_all_of_an_unheld_ticker_is_ignored_but_an_amount_blocks() -> None:
    values = {"A": 100.0, "B": 50.0}
    ok = FrontierScenario(name="x", sell={"A": "all", "GONE": "all"}, buy={"B": 1.0})
    new_values, info = apply_scenario(ok, values)
    assert new_values == {"A": 0.0, "B": 150.0} and "GONE" in info
    blocked = FrontierScenario(name="x", sell={"GONE": 10.0}, buy={"B": 1.0})
    assert apply_scenario(blocked, values)[0] is None
    no_dest = FrontierScenario(name="x", sell={"A": "all"}, buy={"NOPE": 1.0})
    new_values, info = apply_scenario(no_dest, values)
    assert new_values is None and "NOPE" in info


def test_bound_violations() -> None:
    bounds = {"A": (0.1, 0.5), "B": (0.2, 0.2)}
    assert bound_violations(["A", "B"], [0.5, 0.2], bounds) == []
    assert len(bound_violations(["A", "B"], [0.05, 0.2], bounds)) == 1


def test_markowitz_helpers(reference: dict[str, Any]) -> None:
    weekly, freq, tickers, bounds = _weekly_panel_and_bounds(reference)
    mu, cov = parameters(weekly, freq, **SHRINK_KWARGS)
    bl = [bounds[t] for t in tickers]

    ref = optimal_points(mu, cov, bl, RISK_FREE_RATE)
    assert ref.min_vol is not None
    mv = min_volatility_point(mu, cov, bl, RISK_FREE_RATE)
    assert mv.vol == pytest.approx(ref.min_vol.vol, rel=1e-6)

    r_max = max_feasible_return(mu.to_numpy(), bl)
    target = (mv.ret + r_max) / 2
    pt = efficient_return_point(mu, cov, bl, target, RISK_FREE_RATE)
    assert pt.ret == pytest.approx(target, abs=1e-6)
    # weights are rounded to 5 decimals; a pinned money-market bound is not
    assert sum(pt.weights.values()) == pytest.approx(1.0, abs=1e-4)
    for t, (lo, hi) in zip(tickers, bl, strict=True):
        assert lo - 1e-5 <= pt.weights[t] <= hi + 1e-5
    assert pt.vol >= mv.vol - 1e-5  # both are built from weights rounded to 5 decimals

    with pytest.raises(ValueError, match="maximum feasible"):
        efficient_return_point(mu, cov, bl, r_max + 0.01, RISK_FREE_RATE)
    with pytest.raises(ValueError, match="below the minimum-variance"):
        efficient_return_point(mu, cov, bl, mv.ret - 0.01, RISK_FREE_RATE)
