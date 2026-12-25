"""End-to-end regression: the ported pipeline, run under the reference
scenario fakes, reproduces the numbers the legacy script produced.

This is the Phase 3 integration test ("3.6"): every module exercised here was
already regression-tested in isolation; this test proves the wiring between
them is correct too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from portfolio_xray.config import AppConfig
from portfolio_xray.pipeline import run_analysis
from portfolio_xray.testing.fakes import activate
from portfolio_xray.testing.scenario import ReferenceScenario, reference_scenario
from tests.reference_shapes import to_series


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def with_holdings_dir(config: AppConfig, directory: Path) -> AppConfig:
    """The config with the look-through cache in ``directory`` (never the cwd)."""
    lookthrough = config.model.lookthrough.model_copy(update={"holdings_dir": str(directory)})
    return config.model_copy(
        update={"model": config.model.model_copy(update={"lookthrough": lookthrough})}
    )


@pytest.fixture(scope="module")
def analysis(
    scenario: ReferenceScenario,
    example_config: AppConfig,
    examples_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Any:
    config = with_holdings_dir(example_config, tmp_path_factory.mktemp("holdings"))
    with activate(scenario.yahoo, scenario.http):
        return run_analysis(config, examples_dir / "example_portfolio.csv", as_of=scenario.as_of)


def test_portfolio_and_totals(analysis: Any, reference: dict[str, Any]) -> None:
    assert (
        analysis.as_of == reference["meta"]["as_of"]
        or str(analysis.as_of) == reference["meta"]["as_of"]
    )
    assert analysis.total_value == pytest.approx(reference["portfolio"]["total_value"])
    assert analysis.values == pytest.approx(reference["portfolio"]["etf_values"])
    assert analysis.bond_values == pytest.approx(reference["portfolio"]["bond_values"])
    assert {k: list(v) for k, v in analysis.bounds.items()} == reference["bounds"]


def test_mean_variance(analysis: Any, reference: dict[str, Any]) -> None:
    ref = reference["mean_variance"]
    mv = analysis.mean_variance
    assert mv.weights == pytest.approx(ref["weights"], abs=1e-6)
    assert [mv.expected_return, mv.expected_vol, mv.sharpe] == pytest.approx(
        ref["performance"], rel=1e-6
    )


def test_black_litterman(analysis: Any, reference: dict[str, Any]) -> None:
    ref = reference["black_litterman"]
    bl = analysis.black_litterman
    assert bl.weights == pytest.approx(ref["weights"], abs=1e-6)
    assert [bl.expected_return, bl.expected_vol, bl.sharpe] == pytest.approx(
        ref["performance"], rel=1e-6
    )
    mu_bl = to_series(ref["mu_bl"])
    np.testing.assert_allclose(
        bl.mu_bl.sort_index().to_numpy(), mu_bl.sort_index().to_numpy(), atol=1e-9
    )
    # prior_weights depends on mark-to-market current values (a real bug once
    # sent every position through the broker-price fallback silently): pin it
    # down explicitly rather than relying on mu_bl alone to catch a mismatch.
    prior_weights = to_series(ref["prior_weights"])
    np.testing.assert_allclose(
        bl.prior_weights.sort_index().to_numpy(),
        prior_weights.sort_index().to_numpy(),
        rtol=1e-6,
    )
    pi = to_series(ref["pi"])
    np.testing.assert_allclose(bl.pi.sort_index().to_numpy(), pi.sort_index().to_numpy(), rtol=1e-6)


def test_fixed_income(analysis: Any, reference: dict[str, Any]) -> None:
    (ref_bond,) = reference["fixed_income"]["bonds"]
    (bond,) = analysis.bonds
    assert bond.isin == ref_bond["isin"]
    assert bond.ytm == pytest.approx(ref_bond["ytm"], abs=1e-6)
    assert bond.modified_duration == pytest.approx(ref_bond["modified_duration"], rel=1e-6)


def test_risk_decomposition(analysis: Any, reference: dict[str, Any]) -> None:
    assert analysis.portfolio_vol == pytest.approx(reference["risk"]["portfolio_vol"], rel=1e-6)
    assert analysis.diversification["enb"] == pytest.approx(
        reference["risk"]["diversification"]["enb"], rel=1e-6
    )


def test_currency_exposure(analysis: Any, reference: dict[str, Any]) -> None:
    assert analysis.currency_metrics["usd_pct"] == pytest.approx(
        reference["currency"]["metrics"]["usd_pct"], rel=1e-6
    )


def test_factor_beta(analysis: Any, reference: dict[str, Any]) -> None:
    assert analysis.factor_beta == pytest.approx(reference["factors"]["factor_beta"], rel=1e-2)


def test_stress(analysis: Any, reference: dict[str, Any]) -> None:
    all_results = (
        reference["stress"]["historical_results"] + reference["stress"]["parametric_results"]
    )
    worst_ref = min(r["Perdita %"] for r in all_results)
    worst_got = min(r.loss_pct for r in analysis.stress.historical + analysis.stress.parametric)
    assert worst_got == pytest.approx(worst_ref, rel=1e-6)


def test_monte_carlo(analysis: Any, reference: dict[str, Any]) -> None:
    for method in ("gbm", "bootstrap", "multivariate"):
        got = analysis.monte_carlo.summaries[method]
        ref = reference["monte_carlo"]["simulations"][method]
        for p in (5, 50, 95):
            assert got.percentiles[p] == pytest.approx(ref["percentiles"][str(p)], rel=1e-6)


def test_frontier(analysis: Any, reference: dict[str, Any]) -> None:
    _ret, _vol, sharpe = analysis.frontier.current
    assert sharpe == pytest.approx(reference["frontier"]["current"]["sharpe"], rel=1e-6)
    assert analysis.frontier.points.max_sharpe is not None
    assert analysis.frontier.points.max_sharpe.sharpe == pytest.approx(
        reference["frontier"]["max_sharpe"]["sharpe"], rel=1e-6
    )


def test_frontier_scenarios_with_tax_and_bounds_flag(
    analysis: Any, reference: dict[str, Any]
) -> None:
    ref = reference["frontier"]["scenarios"]
    got = analysis.frontier.scenarios
    assert len(got) == len(ref)
    for sc, r in zip(got, ref, strict=True):
        if "skipped" in r:
            assert sc.metrics is None
            continue
        assert sc.metrics is not None
        assert sc.metrics[2] == pytest.approx(r["sharpe"], rel=1e-6)
        assert sc.delta_sharpe == pytest.approx(r["delta_sharpe"], rel=1e-6)
        assert sc.tax == pytest.approx(r["tax"], rel=1e-9, abs=1e-9)
        assert bool(sc.out_of_bounds) == r["out_of_bounds"]


def test_mean_variance_net_of_tax(analysis: Any, reference: dict[str, Any]) -> None:
    ref = reference["mean_variance"]["net_of_tax"]
    net = analysis.mean_variance_net_of_tax
    assert net is not None
    assert net.result.weights == pytest.approx(ref["weights"], abs=1e-5)
    assert net.tax_due == pytest.approx(ref["tax_due"], rel=1e-4)
    assert net.tax_rate == pytest.approx(ref["tax_rates"])
    assert analysis.mean_variance.diagnostics.has("mv_on_constraints")
    assert len(analysis.mean_variance.corners) == len(reference["mean_variance"]["corners"])


def test_lookthrough(analysis: Any, reference: dict[str, Any]) -> None:
    lt = analysis.lookthrough
    assert lt is not None
    ref = reference["lookthrough"]
    metrics = reference["section_metrics"]["Concentrazione"]
    assert lt.coverage_summary.fraction == pytest.approx(metrics["lookthrough_copertura"])
    assert len(lt.companies) == len(ref["by_company"]["data"])
    assert lt.concentration.hhi_funds == pytest.approx(metrics["hhi_etf"])
    assert lt.concentration.hhi_companies == pytest.approx(metrics["hhi_titoli"])
    assert lt.concentration.top_shares[10] == pytest.approx(metrics["peso_top10"])
    assert lt.concentration.highlight_portfolio == pytest.approx(metrics["peso_mag7"])
    assert lt.concentration.highlight_benchmark == pytest.approx(ref["highlight_group_bench_share"])
    assert lt.overlap is not None
    assert lt.overlap.n_multi == ref["overlap_summary"]["n_multi"]
    assert len(lt.pairs) == len(ref["overlap_pairs"]["data"])
    assert len(lt.venn) == len(lt.pairs)


def test_lookthrough_is_skipped_below_the_minimum_coverage(
    scenario: ReferenceScenario,
    example_config: AppConfig,
    examples_dir: Path,
    tmp_path: Path,
) -> None:
    """With every source unreachable and a high bar, the section is dropped
    with a warning instead of reporting unrepresentative companies."""
    config = with_holdings_dir(example_config, tmp_path)
    config = config.model_copy(
        update={
            "model": config.model.model_copy(
                update={
                    "lookthrough": config.model.lookthrough.model_copy(
                        update={"min_coverage": 0.999}
                    )
                }
            )
        }
    )
    with activate(scenario.yahoo, scenario.http):
        result = run_analysis(config, examples_dir / "example_portfolio.csv", as_of=scenario.as_of)
    assert result.lookthrough is None
    assert result.diagnostics.has("lookthrough_low_coverage")


def test_lookthrough_can_be_disabled(
    scenario: ReferenceScenario,
    example_config: AppConfig,
    examples_dir: Path,
    tmp_path: Path,
) -> None:
    config = with_holdings_dir(example_config, tmp_path)
    off = config.model.lookthrough.model_copy(update={"enabled": False})
    config = config.model_copy(
        update={"model": config.model.model_copy(update={"lookthrough": off})}
    )
    with activate(scenario.yahoo, scenario.http):
        result = run_analysis(config, examples_dir / "example_portfolio.csv", as_of=scenario.as_of)
    assert result.lookthrough is None
    assert not result.diagnostics.has("lookthrough_low_coverage")


def test_pipeline_without_views_uses_the_prior(
    scenario: ReferenceScenario, example_config: AppConfig, examples_dir: Path, tmp_path: Path
) -> None:
    """With no Black-Litterman views the posterior is the prior (the library
    cannot be instantiated without views): the run must not fail."""
    config = with_holdings_dir(example_config, tmp_path).model_copy(update={"views": []})
    with activate(scenario.yahoo, scenario.http):
        result = run_analysis(config, examples_dir / "example_portfolio.csv", as_of=scenario.as_of)
    bl = result.black_litterman
    assert bl.view_diagnostics == []
    assert list(bl.mu_bl) == pytest.approx(list(bl.pi))


def unvalued(examples_dir: Path, **changes: Any) -> Any:
    """The example portfolio as it comes from the manual form: no value, no price."""
    from portfolio_xray.importers import load_portfolio
    from portfolio_xray.portfolio.schema import Portfolio

    positions = tuple(
        p.model_copy(update={"value": 0.0, "price": None, **changes})
        for p in load_portfolio(examples_dir / "example_portfolio.csv").positions
    )
    return Portfolio(positions=positions, total_value=0.0, cash=0.0)


def test_positions_without_a_value_are_valued_from_the_market(
    scenario: ReferenceScenario, example_config: AppConfig, examples_dir: Path, tmp_path: Path
) -> None:
    from portfolio_xray.diagnostics import Diagnostics
    from portfolio_xray.pipeline import _value_from_market

    config = with_holdings_dir(example_config, tmp_path)
    diagnostics = Diagnostics()
    with activate(scenario.yahoo, scenario.http):
        valued = _value_from_market(unvalued(examples_dir), config, diagnostics)
    funds = [p for p in valued.positions if p.isin in config.instruments]
    assert funds
    for p in funds:
        assert p.price is not None and p.price > 0
        assert p.value == pytest.approx(p.quantity * p.price, abs=0.01)
    # the market price is not the average cost
    assert any(abs(p.price / (p.average_cost or 1) - 1) > 0.01 for p in funds if p.price)
    assert valued.total_value == pytest.approx(sum(p.value for p in valued.positions))
    assert "fund_valued_at_cost" not in diagnostics.codes()


def test_a_bond_without_a_value_is_valued_at_cost(
    scenario: ReferenceScenario, example_config: AppConfig, examples_dir: Path, tmp_path: Path
) -> None:
    from portfolio_xray.diagnostics import Diagnostics
    from portfolio_xray.pipeline import _value_from_market

    config = with_holdings_dir(example_config, tmp_path)
    diagnostics = Diagnostics()
    with activate(scenario.yahoo, scenario.http):
        valued = _value_from_market(unvalued(examples_dir), config, diagnostics)
    bond = valued.get("IT0005547408")
    assert bond is not None and bond.average_cost is not None
    assert bond.value == pytest.approx(bond.quantity * bond.average_cost / 100, abs=0.01)
    assert diagnostics.has("bond_valued_at_cost")


def test_a_fund_with_no_market_price_is_valued_at_cost(
    scenario: ReferenceScenario, example_config: AppConfig, examples_dir: Path, tmp_path: Path
) -> None:
    from portfolio_xray.diagnostics import Diagnostics
    from portfolio_xray.pipeline import _value_from_market

    instruments = dict(example_config.instruments)
    instruments["IE00B4L5Y983"] = instruments["IE00B4L5Y983"].model_copy(
        update={"ticker": "NOPRICE.XX", "ticker_alternatives": []}
    )
    config = with_holdings_dir(example_config, tmp_path).model_copy(
        update={"instruments": instruments}
    )
    diagnostics = Diagnostics()
    with activate(scenario.yahoo, scenario.http):
        valued = _value_from_market(unvalued(examples_dir), config, diagnostics)
    fund = valued.get("IE00B4L5Y983")
    assert fund is not None and fund.average_cost is not None
    assert fund.value == pytest.approx(fund.quantity * fund.average_cost, abs=0.01)
    assert diagnostics.has("fund_valued_at_cost")


def test_positions_that_have_a_value_are_left_alone(
    scenario: ReferenceScenario, example_config: AppConfig, examples_dir: Path
) -> None:
    from portfolio_xray.diagnostics import Diagnostics
    from portfolio_xray.importers import load_portfolio
    from portfolio_xray.pipeline import _value_from_market

    raw = load_portfolio(examples_dir / "example_portfolio.csv")
    assert _value_from_market(raw, example_config, Diagnostics()) is raw
