"""Regression of the stress-testing unit against the legacy reference
(``_st_variazione_periodo``, ``_serie_copre_inizio``, ``_st_replay_storico``,
``_st_stampa_fonti``, ``_st_stima_beta``, ``_st_perdita_bond``,
``_st_esegui_storici``, ``_st_esegui_parametrici``).

The legacy versions of the replay and beta functions fetch their own price
series over the network (``scarica_serie_singola``/``serie_in_eur``); the
ported functions take already-fetched series as plain arguments (see the
module docstring of ``portfolio_analyzer.risk.stress``). So this test builds
the ``candidates``/``proxy_series``/``fallback_series``/``market_series``
mappings itself from the same synthetic fakes the legacy reference was
produced from (``portfolio_analyzer.testing.scenario.reference_scenario``),
reusing the fetch/EUR-conversion pattern of ``tests/test_prices_splice.py``
(re-derived locally here, not imported test-to-test).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

from portfolio_analyzer.config.models import FactorShock, HistoricalScenario, ParametricScenario
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import Interval, Period
from portfolio_analyzer.prices.cleaning import remove_transient_spikes
from portfolio_analyzer.prices.resample import cut_and_resample
from portfolio_analyzer.risk.stress import (
    FactorSensitivities,
    estimate_betas,
    estimate_factor_sensitivities,
    historical_replay,
    run_historical,
    run_parametric,
    uncovered_weights,
)
from portfolio_analyzer.testing.scenario import ReferenceScenario, reference_scenario

#: Ticker -> long-history proxy, and proxy -> fallback (mirrors
#: examples/config.example.yaml and tests/test_prices_splice.py).
PROXIES: dict[str, str | None] = {
    "EUNL.DE": "URTH",
    "SXR8.DE": "SPY",
    "IS3N.DE": "EEM",
    "XMEU.DE": "IEUR",
    "IUSN.DE": "SCZ",
    "QDVE.DE": "XLK",
    "IS3Q.DE": "QUAL",
    "XEON.DE": None,
}
FALLBACKS: dict[str, str] = {
    "EUNL.DE": "IOO",
    "XMEU.DE": "VGK",
    "IUSN.DE": "IWM",
    "IS3Q.DE": "IOO",
}
CASH_LIKE = {"XEON.DE"}
TICKERS = ["EUNL.DE", "SXR8.DE", "IS3N.DE", "XMEU.DE", "IUSN.DE", "QDVE.DE", "XEON.DE", "IS3Q.DE"]
MARKET_PROXY = "ACWI"
DIRTY = "QDVE.DE"

_USD_TICKERS = {"URTH", "SPY", "EEM", "IEUR", "SCZ", "XLK", "QUAL", "IOO", "VGK", "IWM", "ACWI"}


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def _direct(scenario: ReferenceScenario, ticker: str, period: Period, interval: Interval) -> Any:
    """Cleaned close series by ticker, like the price layer would provide
    (mirrors ``make_fetch`` in ``tests/test_prices_splice.py``)."""
    if ticker == DIRTY:
        raw = remove_transient_spikes(scenario.yahoo.daily(ticker), ticker)
    elif scenario.market.has(ticker):
        raw = scenario.market.series(ticker)
    else:
        return None
    return cut_and_resample(raw, period, interval)


def _to_eur(scenario: ReferenceScenario, series: Any, ticker: str, interval: Interval) -> Any:
    """The legacy ``serie_in_eur`` for the USD tickers of the scenario
    (mirrors ``make_to_eur`` in ``tests/test_prices_splice.py``)."""
    if ticker not in _USD_TICKERS or series is None:
        return series
    rate = scenario.fx.round(4)
    fx = cut_and_resample(rate, "max", interval)
    assert fx is not None
    idx = pd.DatetimeIndex(series.index)
    aligned = fx.reindex(fx.index.union(idx)).ffill().bfill().reindex(idx)
    out = pd.Series(series.to_numpy() / aligned.to_numpy(), index=series.index, name=series.name)
    return out.dropna()


def _build_candidates(
    scenario: ReferenceScenario,
) -> dict[str, list[tuple[str, Any]]]:
    candidates: dict[str, list[tuple[str, Any]]] = {}
    for t in TICKERS:
        if t in CASH_LIKE:
            continue
        lst: list[tuple[str, Any]] = [("direct", _direct(scenario, t, "max", "1d"))]
        for prx in (PROXIES.get(t), FALLBACKS.get(t)):
            if prx:
                direct_prx = _direct(scenario, prx, "max", "1d")
                lst.append((f"proxy:{prx}", _to_eur(scenario, direct_prx, prx, "1d")))
        candidates[t] = lst
    return candidates


def _historical_scenarios(reference: dict[str, Any]) -> list[HistoricalScenario]:
    scenarios = []
    for name, s in reference["stress"]["historical_scenarios"].items():
        scenarios.append(
            HistoricalScenario(
                name=name,
                start=date.fromisoformat(s["inizio"]),
                end=date.fromisoformat(s["fine"]),
                rate_shock_bps=s["shock_tassi_bps"],
                description=s["descr"],
            )
        )
    return scenarios


def _parametric_scenarios(reference: dict[str, Any]) -> list[ParametricScenario]:
    scenarios = []
    for name, s in reference["stress"]["parametric_scenarios"].items():
        scenarios.append(
            ParametricScenario(
                name=name,
                market_shock=s["shock_mercato"],
                rate_shock_bps=s["shock_tassi_bps"],
                factor=FactorShock(ticker=s["fattore"]["ticker"], shock=s["fattore"]["shock"])
                if s.get("fattore")
                else None,
                extra=dict(s.get("extra", {})),
                description=s["descr"],
            )
        )
    return scenarios


# --------------------------------------------------------------- replay
def test_historical_replay_matches_the_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    candidates = _build_candidates(scenario)
    scenarios = _historical_scenarios(reference)

    replay = historical_replay(TICKERS, candidates, scenarios, cash_like=CASH_LIKE)
    ref_replay = reference["stress"]["replay"]

    for scen in scenarios:
        ref_row = ref_replay[scen.name]
        got_row = replay[scen.name]
        for t in TICKERS:
            ref_change, ref_source = ref_row[t]
            got_change, got_source = got_row[t]
            if ref_change is None:
                assert got_change is None
            else:
                assert got_change == pytest.approx(ref_change, rel=1e-9)
            # Source strings differ in language (English vs Italian); compare
            # only up to the direct/proxy/cash/n.a. distinction.
            assert (got_source == "cash") == (ref_source == "monetario")
            assert got_source.startswith("proxy") == ref_source.startswith("proxy:")
            assert (got_source == "n/a") == (ref_source == "n.d.")
            assert (got_source == "direct") == (ref_source == "diretto")


def test_uncovered_weights_matches_the_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    candidates = _build_candidates(scenario)
    scenarios = _historical_scenarios(reference)
    replay = historical_replay(TICKERS, candidates, scenarios, cash_like=CASH_LIKE)

    values: dict[str, float] = reference["portfolio"]["etf_values"]
    uncovered = uncovered_weights(replay, values)

    # The reference scenario is designed so that every ticker is covered in
    # every historical scenario (confirmed, not assumed): the legacy
    # reference has an empty `uncovered` dict.
    assert reference["stress"]["uncovered"] == {}
    assert uncovered == {}


# --------------------------------------------------------------- betas
def test_estimate_betas_matches_the_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    market_series = _direct(scenario, MARKET_PROXY, "5y", "1wk")
    proxy_series = {}
    fallback_series = {}
    for t in TICKERS:
        proxy = PROXIES.get(t)
        proxy_series[t] = _direct(scenario, proxy, "5y", "1wk") if proxy else None
        fallback = FALLBACKS.get(t)
        fallback_series[t] = _direct(scenario, fallback, "5y", "1wk") if fallback else None

    beta_fallback = {
        "EUNL.DE": 1.00,
        "SXR8.DE": 1.00,
        "IS3N.DE": 1.10,
        "XMEU.DE": 0.95,
        "IUSN.DE": 1.15,
        "QDVE.DE": 1.30,
        "XEON.DE": 0.00,
        "IS3Q.DE": 0.90,
    }

    diagnostics = Diagnostics()
    betas = estimate_betas(
        TICKERS,
        market_series,
        proxy_series,
        fallback_series,
        beta_fallback,
        cash_like=CASH_LIKE,
        diagnostics=diagnostics,
    )
    ref_betas = reference["stress"]["betas"]
    for t in TICKERS:
        assert round(betas[t], 3) == pytest.approx(ref_betas[t], abs=1e-9)


def test_estimate_factor_sensitivities_matches_the_legacy(
    scenario: ReferenceScenario, reference: dict[str, Any]
) -> None:
    market_series = _direct(scenario, MARKET_PROXY, "5y", "1wk")
    proxy_series = {}
    fallback_series = {}
    for t in TICKERS:
        proxy = PROXIES.get(t)
        proxy_series[t] = _direct(scenario, proxy or t, "5y", "1wk")
        fallback = FALLBACKS.get(t)
        fallback_series[t] = _direct(scenario, fallback, "5y", "1wk") if fallback else None

    for name, ref in reference["stress"]["factor_sensitivities"].items():
        ticker = reference["stress"]["parametric_scenarios"][name]["fattore"]["ticker"]
        got = estimate_factor_sensitivities(
            TICKERS,
            market_series,
            _direct(scenario, ticker, "5y", "1wk"),
            proxy_series,
            fallback_series,
            cash_like=CASH_LIKE,
            factor_name=ticker,
        )
        assert got.factor_beta == pytest.approx(ref["factor_beta"], rel=1e-9)
        for t in TICKERS:
            assert got.gamma[t] == pytest.approx(ref["gamma"][t], abs=1e-9)
        assert got.gamma["XEON.DE"] == 0.0


def test_missing_factor_series_means_no_sector_shock() -> None:
    diagnostics = Diagnostics()
    got = estimate_factor_sensitivities(
        ["A", "B"], None, None, {}, {}, factor_name="QQQ", diagnostics=diagnostics
    )
    assert got.factor_beta is None and got.gamma == {"A": 0.0, "B": 0.0}
    assert diagnostics.has("stress_factor_unavailable")

    scenario = ParametricScenario(
        name="s", market_shock=-0.1, factor=FactorShock(ticker="QQQ", shock=-0.3)
    )
    (res,) = run_parametric([scenario], {"A": 1.0}, {"A": 100.0}, {}, {}, {}, 100.0, {"s": got})
    assert res.loss_pct == pytest.approx(-0.1)


def test_factor_shock_is_the_part_beyond_the_market() -> None:
    scenario = ParametricScenario(
        name="s", market_shock=-0.1, factor=FactorShock(ticker="QQQ", shock=-0.3)
    )
    sens = {"s": FactorSensitivities({"A": 0.5}, 1.2)}
    (res,) = run_parametric([scenario], {"A": 1.0}, {"A": 100.0}, {}, {}, {}, 100.0, sens)
    # beta*market + gamma*(factor - bf*market) = -0.1 + 0.5*(-0.3 + 0.12)
    assert res.loss_pct == pytest.approx(-0.1 + 0.5 * (-0.3 + 1.2 * 0.1))


# --------------------------------------------------------------- results
def test_run_historical_and_parametric_match_the_legacy(reference: dict[str, Any]) -> None:
    bond = reference["fixed_income"]["bonds"][0]
    isin = bond["isin"]
    bond_values = {isin: bond["value"]}
    bond_durations = {isin: bond["modified_duration"]}
    bond_names = {isin: bond["name"]}

    values: dict[str, float] = reference["portfolio"]["etf_values"]
    total_value = reference["portfolio"]["total_value"]

    # Reuse the legacy's own recorded replay/betas (already regression-tested
    # above by `historical_replay`/`estimate_betas`) as inputs, so this test
    # isolates `run_historical`/`run_parametric`'s arithmetic.
    ref_replay = {
        scen: {t: tuple(v) for t, v in row.items()}
        for scen, row in reference["stress"]["replay"].items()
    }
    betas = reference["stress"]["betas"]
    sensitivities = {
        name: FactorSensitivities(ref["gamma"], ref["factor_beta"])
        for name, ref in reference["stress"]["factor_sensitivities"].items()
    }

    historical_scenarios = _historical_scenarios(reference)
    parametric_scenarios = _parametric_scenarios(reference)

    hist_results = run_historical(
        historical_scenarios,
        ref_replay,
        values,
        bond_values,
        bond_durations,
        bond_names,
        total_value,
    )
    param_results = run_parametric(
        parametric_scenarios,
        betas,
        values,
        bond_values,
        bond_durations,
        bond_names,
        total_value,
        sensitivities,
    )

    ref_hist = {r["Scenario"]: r for r in reference["stress"]["historical_results"]}
    ref_param = {r["Scenario"]: r for r in reference["stress"]["parametric_results"]}

    for result in hist_results:
        expected = ref_hist[result.name]
        assert result.loss_amount == pytest.approx(expected["Perdita €"], rel=1e-9)
        assert result.loss_pct == pytest.approx(expected["Perdita %"], rel=1e-9)
        assert result.value_after == pytest.approx(expected["Valore dopo"], rel=1e-9)
        assert sorted(result.proxies_used) == sorted(expected["_proxy"])

    for result in param_results:
        expected = ref_param[result.name]
        assert result.loss_amount == pytest.approx(expected["Perdita €"], rel=1e-9)
        assert result.loss_pct == pytest.approx(expected["Perdita %"], rel=1e-9)
        assert result.value_after == pytest.approx(expected["Valore dopo"], rel=1e-9)
        assert result.proxies_used == []


def test_price_change_for_shock_is_linear_in_duration_and_shock() -> None:
    from portfolio_analyzer.risk.stress import price_change_for_shock

    assert price_change_for_shock(5.0, 100.0) == pytest.approx(-0.05)
    assert price_change_for_shock(0.0, 100.0) == pytest.approx(0.0)
    assert price_change_for_shock(5.0, 0.0) == pytest.approx(0.0)
    assert price_change_for_shock(5.0, -100.0) == pytest.approx(0.05)
