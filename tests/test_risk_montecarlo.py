"""Regression of the Monte Carlo simulation against the legacy.

The numbers come from ``tests/fixtures/reference.json``, produced by the
legacy script (``_mc_stima_parametri``, ``_mc_simula_gbm``,
``_mc_storia_mercato``, ``_mc_simula_bootstrap``, ``_mc_simula_multivariata``,
``_mc_riassumi``) on the reference scenario with the clock frozen at
2025-06-30.

``montecarlo.py`` is pure: the legacy fetches its own monthly panel inside
``_mc_stima_parametri`` (via ``prepara_prezzi_estesi``) and its own candidate
series inside ``_mc_storia_mercato``; here that fetching is reproduced with
the same ``fetch``/``to_eur`` pattern as ``tests/test_prices_splice.py``, and
the panel/candidates are then fed to the pure port functions.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.prices.base import Interval, Period
from portfolio_analyzer.prices.cleaning import remove_transient_spikes
from portfolio_analyzer.prices.resample import cut_and_resample
from portfolio_analyzer.prices.splice import build_extended_panel
from portfolio_analyzer.risk.montecarlo import (
    MonteCarloParameters,
    MonteCarloSummary,
    estimate_parameters,
    market_history,
    rebalance_steps,
    simulate_bootstrap,
    simulate_gbm,
    simulate_multivariate,
    summarise,
)
from portfolio_analyzer.testing.scenario import ReferenceScenario, reference_scenario

#: The legacy ``PROXY_LUNGO``/``PROXY_LUNGO_FALLBACK`` for the 8 example
#: ETFs (mirrors ``tests/test_prices_splice.py``'s ``PROXIES``/``FALLBACKS``,
#: confirmed equal to ``reference["legacy_config"]["PROXY_LUNGO"]``).
PROXIES: dict[str, str | None] = {
    "EUNL.DE": "URTH",
    "SXR8.DE": "SPY",
    "IS3N.DE": "EEM",
    "XMEU.DE": "IEUR",
    "IUSN.DE": "SCZ",
    "QDVE.DE": "XLK",
    "XEON.DE": None,
    "IS3Q.DE": "QUAL",
}
FALLBACKS: dict[str, str | None] = {
    "EUNL.DE": "IOO",
    "XMEU.DE": "VGK",
    "IUSN.DE": "IWM",
    "IS3Q.DE": "IOO",
}
#: The scenario serves this ETF from Yahoo with injected bad data (see
#: ``tests/test_prices_splice.py``).
DIRTY = "QDVE.DE"
AS_OF = date(2025, 6, 30)


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def make_fetch(scenario: ReferenceScenario):  # type: ignore[no-untyped-def]
    """Cleaned close series by ticker, like the price layer will provide."""

    def fetch(ticker: str, period: Period = "max", interval: Interval = "1d") -> pd.Series | None:
        if ticker == DIRTY:
            raw = remove_transient_spikes(scenario.yahoo.daily(ticker), ticker)
        elif scenario.market.has(ticker):
            raw = scenario.market.series(ticker)
        else:
            return None
        return cut_and_resample(raw, period, interval)

    return fetch


def make_to_eur(scenario: ReferenceScenario):  # type: ignore[no-untyped-def]
    """The legacy ``serie_in_eur`` for every USD-quoted ticker of the
    synthetic universe (determined from its registered currency, rather than
    a hardcoded ticker list, since this file also needs the market-history
    candidates ``ACWI``/``IWDA.L`` that ``test_prices_splice.py`` does not)."""
    rate = scenario.fx.round(4)

    def to_eur(series: pd.Series, ticker: str, interval: Interval) -> pd.Series:
        if scenario.market.spec(ticker).currency == "EUR":
            return series
        fx = cut_and_resample(rate, "max", interval)
        assert fx is not None
        idx = pd.DatetimeIndex(series.index)
        aligned = fx.reindex(fx.index.union(idx)).ffill().bfill().reindex(idx)
        out = pd.Series(
            series.to_numpy() / aligned.to_numpy(), index=series.index, name=series.name
        )
        return out.dropna()

    return to_eur


# --------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def model_config(reference: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = reference["meta"]["model_config"]
    return cfg


@pytest.fixture(scope="module")
def tickers(reference: dict[str, Any]) -> list[str]:
    return list(reference["portfolio"]["etf_values"])


@pytest.fixture(scope="module")
def monthly_panel(
    scenario: ReferenceScenario, tickers: list[str], model_config: dict[str, Any]
) -> pd.DataFrame:
    """The extended monthly panel ``_mc_stima_parametri`` builds via
    ``prepara_prezzi_estesi(tickers, interval="1mo", ...)`` then ``px =
    px[tickers]``."""
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    panel, _sources = build_extended_panel(
        tickers,
        fetch,
        to_eur,
        PROXIES,
        FALLBACKS,
        "1mo",
        int(model_config["estensione_min_mesi_diretto"]),
        True,
    )
    assert panel is not None
    return panel[tickers]


@pytest.fixture(scope="module")
def mc_params(
    monthly_panel: pd.DataFrame,
    model_config: dict[str, Any],
    reference: dict[str, Any],
    by_ticker: Any,
) -> MonteCarloParameters:
    weights = by_ticker(reference["portfolio"]["etf_values"])
    return estimate_parameters(
        monthly_panel,
        weights,
        cash_like_yields=reference["money_market_yields"],
        min_months=int(model_config["mc_min_mesi_stima"]),
        mu_cap=float(model_config["mc_mu_cap"]),
        mu_floor=float(model_config["mc_mu_floor"]),
        mu_default=float(model_config["mc_mu_default"]),
        mu_discount=float(model_config["mc_sconto_mu"]),
        as_of=AS_OF,
    )


@pytest.fixture(scope="module")
def market_hist(scenario: ReferenceScenario) -> np.ndarray | None:
    """The candidate series of ``_mc_storia_mercato``: ``URTH``, ``ACWI``,
    ``IWDA.L`` monthly, EUR-converted."""
    fetch, to_eur = make_fetch(scenario), make_to_eur(scenario)
    candidates: list[pd.Series | None] = []
    for ticker in ("URTH", "ACWI", "IWDA.L"):
        raw = fetch(ticker, "max", "1mo")
        candidates.append(to_eur(raw, ticker, "1mo") if raw is not None else None)
    return market_history(candidates, min_months=120, as_of=AS_OF)


@pytest.fixture(scope="module")
def gbm_traj(
    mc_params: MonteCarloParameters, reference: dict[str, Any], model_config: dict[str, Any]
) -> np.ndarray:
    mc_ref = reference["monte_carlo"]
    traj = simulate_gbm(
        mc_ref["equity_value"],
        mc_ref["fixed_income_value"],
        mc_params.mu_portfolio,
        mc_params.sigma_portfolio,
        mc_ref["fixed_income_return"],
        mc_ref["fixed_income_vol"],
        float(model_config["mc_versamento"]),
        horizon_years=int(model_config["mc_orizzonte_anni"]),
        n_simulations=int(model_config["mc_n_simulazioni"]),
        steps_per_year=int(model_config["mc_step_per_anno"]),
        seed=int(model_config["mc_seed"]),
    )
    # v4.10: the total-minus-positions residual rides along in every path.
    return traj + reference["monte_carlo"]["residual"]


@pytest.fixture(scope="module")
def bootstrap_traj(
    mc_params: MonteCarloParameters,
    market_hist: np.ndarray | None,
    reference: dict[str, Any],
    model_config: dict[str, Any],
) -> np.ndarray:
    mc_ref = reference["monte_carlo"]
    traj = simulate_bootstrap(
        mc_ref["equity_value"],
        mc_ref["fixed_income_value"],
        mc_params.portfolio_returns,
        mc_ref["fixed_income_return"],
        mc_ref["fixed_income_vol"],
        float(model_config["mc_versamento"]),
        mc_params.mu_portfolio,
        mc_params.sigma_portfolio,
        market_hist,
        horizon_years=int(model_config["mc_orizzonte_anni"]),
        n_simulations=int(model_config["mc_n_simulazioni"]),
        block=int(model_config["mc_blocco"]),
        steps_per_year=int(model_config["mc_step_per_anno"]),
        seed=int(model_config["mc_seed"]) + 1,
    )
    # v4.10: the total-minus-positions residual rides along in every path.
    return traj + reference["monte_carlo"]["residual"]


@pytest.fixture(scope="module")
def multivariate_traj(
    mc_params: MonteCarloParameters, reference: dict[str, Any], model_config: dict[str, Any]
) -> np.ndarray:
    mc_ref = reference["monte_carlo"]
    # legacy MC_RIBILANCIAMENTO = "annuale" -> the port's English literal.
    assert model_config["mc_ribilanciamento"] == "annuale"
    traj = simulate_multivariate(
        mc_ref["equity_value"],
        mc_ref["fixed_income_value"],
        mc_params,
        mc_ref["fixed_income_return"],
        mc_ref["fixed_income_vol"],
        float(model_config["mc_versamento"]),
        "annual",
        horizon_years=int(model_config["mc_orizzonte_anni"]),
        steps_per_year=int(model_config["mc_step_per_anno"]),
        n_simulations=int(model_config["mc_n_sim_multivar"]),
        seed=int(model_config["mc_seed"]) + 2,
    )
    # v4.10: the total-minus-positions residual rides along in every path.
    return traj + reference["monte_carlo"]["residual"]


def _assert_summary_matches(summary: MonteCarloSummary, expected: dict[str, Any]) -> None:
    for pct, value in expected["percentiles"].items():
        assert summary.percentiles[int(pct)] == pytest.approx(value, rel=1e-9)
    assert summary.cagr == pytest.approx(expected["median_cagr"], rel=1e-6)
    assert summary.cvar5 == pytest.approx(expected["cvar5"], rel=1e-6)
    assert summary.prob_below_capital == pytest.approx(expected["prob_below_invested"], abs=1e-9)
    assert summary.prob_doubling == pytest.approx(expected["prob_doubling"], abs=1e-9)


# --------------------------------------------------------------- regressions
def test_estimate_parameters_matches_the_legacy(
    mc_params: MonteCarloParameters, reference: dict[str, Any]
) -> None:
    mc_ref = reference["monte_carlo"]
    assert mc_params.mu_portfolio == pytest.approx(mc_ref["mu_equity"], rel=1e-6)
    assert mc_params.sigma_portfolio == pytest.approx(mc_ref["sigma_equity"], rel=1e-6)

    # ``portfolio_monthly_returns`` is a plain numpy array in the legacy
    # (``rets_comune.values @ pesi_ord``, not a pandas Series), so it is
    # serialised as a bare JSON list rather than the {"index", "values"}
    # shape ``reference_shapes.to_series`` expects.
    expected_returns = np.array(mc_ref["portfolio_monthly_returns"], dtype=float)
    assert len(mc_params.portfolio_returns) == len(expected_returns)
    np.testing.assert_allclose(mc_params.portfolio_returns, expected_returns, rtol=1e-9)

    mv_ref = mc_ref["multivariate_params"]
    assert mc_params.asset_order == mv_ref["asset_order"]
    np.testing.assert_allclose(mc_params.mu_annual, np.array(mv_ref["mu_annua"]), rtol=1e-6)
    np.testing.assert_allclose(mc_params.cov_annual, np.array(mv_ref["cov_annua"]), rtol=1e-6)
    np.testing.assert_allclose(mc_params.weights, np.array(mv_ref["pesi"]), rtol=1e-6)


def test_market_history_matches_the_legacy(
    market_hist: np.ndarray | None, reference: dict[str, Any]
) -> None:
    mc_ref = reference["monte_carlo"]
    assert market_hist is not None
    assert len(market_hist) == mc_ref["market_history_len"]
    np.testing.assert_allclose(market_hist[:5], mc_ref["market_history_head"], rtol=1e-9)


def test_rebalance_steps_annual() -> None:
    assert rebalance_steps("annual", 10, 12) == set(range(11, 119, 12))  # v4.10: t - 1


def test_rebalance_steps_none() -> None:
    assert rebalance_steps(None, 10, 12) == set()


def test_simulate_gbm_matches_the_legacy(
    gbm_traj: np.ndarray, reference: dict[str, Any], model_config: dict[str, Any]
) -> None:
    mc_ref = reference["monte_carlo"]
    summary = summarise(
        gbm_traj,
        initial_value=mc_ref["total"],
        contributed_capital=mc_ref["invested_capital"],
        horizon_years=int(model_config["mc_orizzonte_anni"]),
    )
    _assert_summary_matches(summary, mc_ref["simulations"]["gbm"])
    expected_paths = np.array(mc_ref["simulations"]["gbm"]["trajectories"]["first_paths"])
    np.testing.assert_allclose(gbm_traj[:3, :], expected_paths, rtol=1e-9)


def test_simulate_bootstrap_matches_the_legacy(
    bootstrap_traj: np.ndarray, reference: dict[str, Any], model_config: dict[str, Any]
) -> None:
    mc_ref = reference["monte_carlo"]
    summary = summarise(
        bootstrap_traj,
        initial_value=mc_ref["total"],
        contributed_capital=mc_ref["invested_capital"],
        horizon_years=int(model_config["mc_orizzonte_anni"]),
    )
    _assert_summary_matches(summary, mc_ref["simulations"]["bootstrap"])
    expected_paths = np.array(mc_ref["simulations"]["bootstrap"]["trajectories"]["first_paths"])
    np.testing.assert_allclose(bootstrap_traj[:3, :], expected_paths, rtol=1e-9)


def test_simulate_multivariate_matches_the_legacy(
    multivariate_traj: np.ndarray, reference: dict[str, Any], model_config: dict[str, Any]
) -> None:
    mc_ref = reference["monte_carlo"]
    summary = summarise(
        multivariate_traj,
        initial_value=mc_ref["total"],
        contributed_capital=mc_ref["invested_capital"],
        horizon_years=int(model_config["mc_orizzonte_anni"]),
    )
    _assert_summary_matches(summary, mc_ref["simulations"]["multivariate"])
    expected_paths = np.array(mc_ref["simulations"]["multivariate"]["trajectories"]["first_paths"])
    np.testing.assert_allclose(multivariate_traj[:3, :], expected_paths, rtol=1e-9)


def test_complete_months_drops_the_open_month() -> None:
    from portfolio_analyzer.risk.montecarlo import complete_months

    idx = pd.to_datetime(["2025-04-30", "2025-05-30", "2025-06-30"])
    s = pd.Series([1.0, 2.0, 3.0], index=idx)
    # 2025-06-30 is the last Milan trading day: the month is still open.
    assert list(complete_months(s, date(2025, 6, 30)).index.month) == [4, 5]
    # Once past it, June counts as a complete month.
    assert list(complete_months(s, date(2025, 7, 1)).index.month) == [4, 5, 6]
    # Mid-month: the current month is open.
    assert list(complete_months(s, date(2025, 6, 10)).index.month) == [4, 5]


def test_market_history_picks_the_longest_candidate() -> None:
    short = pd.Series(np.linspace(100, 120, 130))
    long_ = pd.Series(np.linspace(100, 150, 200))
    got = market_history([short, None, long_], min_months=120)
    assert got is not None and len(got) == 199
    assert market_history([short.iloc[:50]], min_months=120) is None
