from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from portfolio_xray.config.models import (
    AppConfig,
    BondConfig,
    FrontierScenario,
    InstrumentConfig,
    ModelConfig,
    MonteCarloConfig,
    StaticSource,
    ViewConfig,
    parse_fraction,
)


def test_parse_fraction() -> None:
    assert parse_fraction("4%") == pytest.approx(0.04)
    assert parse_fraction("25 %") == pytest.approx(0.25)
    assert parse_fraction(4) == pytest.approx(0.04)
    assert parse_fraction(0.04) == pytest.approx(0.04)
    assert parse_fraction(1.0) == 1.0
    assert parse_fraction(-5) == pytest.approx(-0.05)
    assert parse_fraction(-0.05) == pytest.approx(-0.05)
    assert parse_fraction("-5%") == pytest.approx(-0.05)


@pytest.mark.parametrize(
    "build",
    [
        lambda: ModelConfig(mv_cost_horizon_years=0),
        lambda: MonteCarloConfig(steps_per_year=0),
    ],
)
def test_divisors_must_be_positive(build: Any) -> None:
    with pytest.raises(ValidationError):
        build()


def test_model_defaults_match_the_legacy_model_config(reference: dict[str, Any]) -> None:
    legacy = reference["meta"]["model_config"]
    m = ModelConfig()
    assert m.long_term_return == legacy["long_term_return"]
    assert m.mu_shrink_historical == legacy["mu_shrink_storico"]
    assert m.mu_shrink_anchor == legacy["mu_shrink_ancora"]
    assert (m.mu_floor, m.mu_cap, m.mu_discount) == (
        legacy["mu_floor"],
        legacy["mu_cap"],
        legacy["sconto_mu_frontiera"],
    )
    assert m.history_years == legacy["mv_finestra_anni"]
    assert m.risk_free_rate == legacy["risk_free_rate"] == reference["meta"]["risk_free_rate"]
    assert m.bl_rf == reference["meta"]["bl_rf"]
    bl = m.black_litterman
    assert (
        bl.delta == legacy["bl_delta"] and bl.default_confidence == legacy["bl_confidence_default"]
    )
    assert (bl.omega_method, bl.prior) == ("canonical", "portfolio")
    assert m.bounds_delta == legacy["vincoli_delta_pp"] and m.bounds_mode == "fixed"
    lt = m.lookthrough
    assert (lt.cache_days, lt.top_n, lt.top_chart, lt.min_coverage) == (
        legacy["holdings_cache_giorni"],
        legacy["holdings_top_n"],
        legacy["holdings_top_grafico"],
        legacy["holdings_copertura_min"],
    )
    ov = m.overlap
    assert (ov.min_share, ov.max_pairs, ov.venn_per_page) == (
        legacy["overlap_min"],
        legacy["overlap_max_coppie"],
        legacy["overlap_venn_per_pagina"],
    )
    mc = m.monte_carlo
    assert (mc.horizon_years, mc.n_simulations, mc.n_simulations_multivariate) == (
        legacy["mc_orizzonte_anni"],
        legacy["mc_n_simulazioni"],
        legacy["mc_n_sim_multivar"],
    )
    assert (mc.steps_per_year, mc.block, mc.seed, mc.contribution) == (
        legacy["mc_step_per_anno"],
        legacy["mc_blocco"],
        legacy["mc_seed"],
        legacy["mc_versamento"],
    )
    assert (mc.min_months, mc.mu_cap, mc.mu_floor, mc.mu_default, mc.mu_discount) == (
        legacy["mc_min_mesi_stima"],
        legacy["mc_mu_cap"],
        legacy["mc_mu_floor"],
        legacy["mc_mu_default"],
        legacy["mc_sconto_mu"],
    )
    assert mc.rebalancing == "annual"
    assert m.weekly_covariance == legacy["cov_settimanale"]
    assert m.proxy_extension == legacy["usa_estensione_proxy"]
    assert m.proxies_in_eur == legacy["proxy_in_eur"]
    assert m.spike_threshold == legacy["soglia_prezzo_anomalo"]
    assert m.min_months_direct == legacy["estensione_min_mesi_diretto"]
    assert m.fixed_income_vol_default == legacy["vol_fi_proxy"]
    assert (m.frontier.n_portfolios, m.frontier.seed) == (
        legacy["ef_num_portfolios"],
        legacy["ef_seed"],
    )
    assert list(m.rolling_windows_months) == legacy["rolling_finestre_mesi"]
    t = m.thresholds
    assert (t.ratio_amplify, t.ratio_dilute, t.enb_fraction, t.usd_high) == (
        legacy["soglia_ratio_amplifica"],
        legacy["soglia_ratio_diluisce"],
        legacy["soglia_enb_frazione"],
        legacy["soglia_usd_alta"],
    )
    assert (t.highlight_high, t.highlight_overweight, t.overlap_high, t.us_holdings_high) == (
        legacy["soglia_mag7_alta"],
        legacy["soglia_mag7_sovrappeso"],
        legacy["soglia_overlap_alta"],
        legacy["soglia_usa_titoli_alta"],
    )
    assert (t.maxdd_severe, t.sharpe_gap) == (
        legacy["soglia_maxdd_grave"],
        legacy["soglia_sharpe_gap"],
    )
    lc = reference["legacy_config"]
    assert (
        m.factors.proxies == lc["FACTOR_PROXY"]
        and m.factors.market_proxy == lc["FACTOR_MARKET_PROXY"]
    )
    assert m.stress.market_proxy == lc["ST_MARKET_PROXY"]
    hist = {s.start.isoformat(): (s.end.isoformat(), s.rate_shock_bps) for s in m.stress.historical}
    assert hist == {
        v["inizio"]: (v["fine"], v["shock_tassi_bps"]) for v in lc["ST_SCENARI_STORICI"].values()
    }
    assert "^(" + "|".join(m.lookthrough.highlight_group.patterns) + ")$" == lc["MAG7_REGEX"]


def test_instrument_and_bond_validation() -> None:
    inst = InstrumentConfig(ticker="EUNL.DE", bounds=(0.3, 0.65), proxy="URTH")
    assert inst.cash_like is False and inst.beta_fallback == 1.0
    with pytest.raises(ValidationError, match="bounds min"):
        InstrumentConfig(bounds=(0.7, 0.2))
    with pytest.raises(ValidationError):
        InstrumentConfig(bounds=(0.0, 1.5))
    bond = BondConfig(
        isin="IT0005547408",
        name="BTP",
        kind="step_up",
        nominal=8000,
        maturity=date(2027, 6, 13),
        step_up=[{"start": date(2023, 6, 13), "end": date(2025, 6, 13), "rate": 0.0325}],
    )  # type: ignore[list-item]
    assert bond.effective_coupon_freq == 4
    fixed = BondConfig(
        isin="IT0005413171",
        name="BTP",
        kind="fixed_coupon",
        nominal=1000,
        maturity=date(2030, 12, 1),
        coupon_pct=1.65,
    )
    assert fixed.effective_coupon_freq == 2 and fixed.annual_vol is None
    with pytest.raises(ValidationError, match="needs step_up"):
        BondConfig(
            isin="IT0005547408", name="x", kind="step_up", nominal=1, maturity=date(2027, 1, 1)
        )
    with pytest.raises(ValidationError, match="zero_coupon bond with a coupon"):
        BondConfig(
            isin="IT0005547408",
            name="x",
            kind="zero_coupon",
            nominal=1,
            maturity=date(2027, 1, 1),
            coupon_pct=2.0,
        )


def test_views_scenarios_sources() -> None:
    v = ViewConfig(asset="QDVE.DE", benchmark="EUNL.DE", expected_return="3%", confidence="25%")  # type: ignore[arg-type]
    assert v.is_relative and v.expected_return == pytest.approx(0.03) and v.confidence == 0.25
    a = ViewConfig(asset="IE00B4L5Y983", expected_return=0.08)
    assert not a.is_relative and a.confidence == 0.25
    s = FrontierScenario(name="x", sell={"QDVE.DE": "all", "XEON.DE": 5000}, buy={"EUNL.DE": 1.0})
    assert s.sell["QDVE.DE"] == "all" and s.new_money == 0.0
    static = StaticSource(
        holdings=[{"name": "Apple Inc", "country": "United States", "weight": 14.2}],  # type: ignore[list-item]
        residuals=[("United States", 42.5)],
        sector="Information Technology",
    )
    assert static.type == "static" and static.note is None


def test_app_config_lookups() -> None:
    cfg = AppConfig(
        instruments={
            "IE00B4L5Y983": InstrumentConfig(ticker="EUNL.DE"),
            "LU0290358497": InstrumentConfig(ticker="XEON.DE", cash_like=True),
        },
        bonds=[
            BondConfig(
                isin="IT0005547408",
                name="BTP",
                kind="zero_coupon",
                nominal=1,
                maturity=date(2027, 6, 13),
            )
        ],
    )
    assert cfg.ticker_of("IE00B4L5Y983") == "EUNL.DE" and cfg.ticker_of("XX") is None
    assert cfg.isin_of("XEON.DE") == "LU0290358497"
    assert cfg.resolve_key("EUNL") == cfg.resolve_key("EUNL.DE") == "IE00B4L5Y983"
    assert cfg.resolve_key("eunl") == "IE00B4L5Y983" and cfg.resolve_key("ZZZZ") is None
    assert cfg.bond("IT0005547408") is not None and cfg.bond_isins == {"IT0005547408"}
    with pytest.raises(ValidationError, match="both as bond and instrument"):
        AppConfig(
            instruments={"IT0005547408": InstrumentConfig()},
            bonds=[
                BondConfig(
                    isin="IT0005547408",
                    name="b",
                    kind="zero_coupon",
                    nominal=1,
                    maturity=date(2027, 1, 1),
                )
            ],
        )
    with pytest.raises(ValidationError):
        AppConfig(instruments={"bad": InstrumentConfig()})
    with pytest.raises(ValidationError):
        AppConfig(unexpected=1)  # type: ignore[call-arg]


@pytest.mark.parametrize("freq", [1, 2, 3, 4, 6, 12])
def test_coupon_frequencies_that_divide_the_year(freq: int) -> None:
    bond = BondConfig(
        isin="IT0005413171",
        name="BTP",
        kind="fixed_coupon",
        nominal=1000,
        maturity=date(2030, 12, 1),
        coupon_pct=1.65,
        coupon_freq=freq,
    )
    assert bond.effective_coupon_freq == freq


@pytest.mark.parametrize("freq", [5, 7, 8, 9, 10, 11])
def test_coupon_frequencies_that_do_not_divide_the_year_are_refused(freq: int) -> None:
    with pytest.raises(ValidationError, match="must divide 12"):
        BondConfig(
            isin="IT0005413171",
            name="BTP",
            kind="fixed_coupon",
            nominal=1000,
            maturity=date(2030, 12, 1),
            coupon_pct=1.65,
            coupon_freq=freq,
        )
