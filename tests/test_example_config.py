"""The example configuration reproduces the legacy PORTFOLIO_CONFIG captured
in the fixture, entry by entry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from portfolio_analyzer.config import AppConfig, load_config
from portfolio_analyzer.config.models import StaticSource

LEGACY_COUNTRY = {
    "Stati Uniti": "United States",
    "Irlanda": "Ireland",
    "Altri paesi": "Other countries",
}
LEGACY_SECTOR = {"Tecnologia": "Information Technology"}
LEGACY_CCY = {"ALTRO": "OTHER"}
LEGACY_RELIABILITY = {"alta": "high", "media": "medium", "bassa": "low"}
LEGACY_NOTE = {"diretto": "direct", "proxy": "proxy", "parziale": "partial"}


@pytest.fixture(scope="module")
def example(examples_dir: Path) -> AppConfig:
    loaded = load_config(examples_dir / "config.example.yaml")
    assert loaded.diagnostics.codes() == ["unknown_scenario_instrument"]  # the ZZZZ.DE scenario
    return loaded.config


def by_ticker(cfg: AppConfig) -> dict[str, Any]:
    return {c.ticker: c for c in cfg.instruments.values()}


def test_instruments_match_legacy(example: AppConfig, reference: dict[str, Any]) -> None:
    lc = reference["legacy_config"]
    assert {i: c.ticker for i, c in example.instruments.items()} == lc["ISIN_TO_YF"]
    inst = by_ticker(example)
    for t, c in inst.items():
        assert list(c.bounds or ()) == lc["BL_ETF_BOUNDS"][t], t
        assert c.proxy == lc["PROXY_LUNGO"][t], t
        assert c.proxy_fallback == lc["PROXY_LUNGO_FALLBACK"].get(t), t
        assert c.beta_fallback == lc["BETA_FALLBACK"][t], t
        assert c.ticker_alternatives == lc["TICKER_ALTERNATIVI"].get(t, []), t
        assert c.cash_like == (t in lc["TICKER_MONETARI"]), t
        expected_ccy = {LEGACY_CCY.get(k, k): v for k, v in lc["CURRENCY_MAP"][t].items()}
        assert c.currency_exposure == pytest.approx(expected_ccy), t
        assert c.currency_reliability == LEGACY_RELIABILITY[lc["CURRENCY_AFFIDABILITA"][t]], t
    assert example.portfolio.unknown_isin == ("error" if lc["ISIN_SCONOSCIUTO_BLOCCA"] else "warn")
    assert example.sources.ticker_currency_overrides == lc["VALUTA_PROXY"]
    assert example.model.bounds_mode == "fixed" and lc["VINCOLI_MODALITA"] == "fissi"
    assert example.model.bounds_delta == lc["VINCOLI_DELTA_PP"]


def test_holdings_sources_match_legacy(example: AppConfig, reference: dict[str, Any]) -> None:
    lc = reference["legacy_config"]["HOLDINGS_FONTI"]
    inst = by_ticker(example)
    for t, c in inst.items():
        legacy_sources = lc.get(t, [])
        assert len(c.holdings_sources) == len(legacy_sources), t
        for src, leg in zip(c.holdings_sources, legacy_sources, strict=True):
            assert src.name == leg["nome"] or (src.type == "static")
            assert src.note == LEGACY_NOTE[leg["nota"]]
            if leg["tipo"] == "ishares":
                assert src.type == "ishares"
                assert (src.product_id, src.slug) == (leg["id"], leg["slug"])
            elif leg["tipo"] == "dws":
                assert src.type == "xtrackers" and src.isin == leg["isin"]
            elif leg["tipo"] == "ssga":
                assert src.type == "ssga" and src.ticker == leg["ticker"]
            elif leg["tipo"] == "statico":
                assert isinstance(src, StaticSource)
                data = leg["dati"]
                assert src.as_of is not None and src.as_of.isoformat() == data["data"]
                assert src.sector == LEGACY_SECTOR[data["settore"]]
                assert [(h.name, h.country, h.weight) for h in src.holdings] == [
                    (n, LEGACY_COUNTRY[p], w) for n, p, w in data["titoli"]
                ]
                assert [list(r) for r in src.residuals] == [
                    [LEGACY_COUNTRY[p], w] for p, w in data["residui"]
                ]
            else:  # pragma: no cover
                raise AssertionError(leg["tipo"])


def test_bonds_views_scenarios_match_legacy(example: AppConfig, reference: dict[str, Any]) -> None:
    lc = reference["legacy_config"]
    (bond,) = example.bonds
    (leg,) = lc["BL_FIXED_INCOME"]
    assert (bond.isin, bond.name, bond.nominal) == (leg["isin"], leg["nome"], leg["nominale"])
    assert bond.kind == "step_up" and leg["tipo"] == "BTP"
    assert bond.accrual_start is not None and bond.accrual_start.isoformat() == leg["godimento"]
    assert bond.maturity.isoformat() == leg["scadenza"]
    assert [[p.start.isoformat(), p.end.isoformat(), p.rate] for p in bond.step_up] == leg[
        "step_up"
    ]
    assert bond.effective_coupon_freq == leg["cedola_freq"]
    assert bond.final_premium_pct == leg["premio_finale_pct"]
    assert bond.annual_vol == leg["vol_annua"]

    (view,) = example.views
    (lv,) = lc["BL_VIEWS"]
    assert lv["tipo"] == "relativa" and view.is_relative
    assert [view.asset, view.benchmark] == lv["asset"]
    assert (view.expected_return, view.confidence) == (lv["rendimento"], lv["confidenza"])

    # v4.9+: the scenarios are generated from the CSV around the core funds;
    # only the hand-written extras live in the config.
    assert [example.resolve_key(k) for k in example.scenarios.core] == [
        example.isin_of(t) for t in lc["EF_NUCLEO"]
    ]
    assert (
        example.instruments[example.isin_of("XEON.DE") or ""].tax_rate
        == (lc["ALIQUOTE_FISCALI"]["XEON.DE"])
    )
    assert example.model.tax_default_rate == reference["meta"]["model_config"]["aliquota_default"]
    assert (
        example.model.mv_cost_horizon_years
        == (reference["meta"]["model_config"]["mv_orizzonte_costi_anni"])
    )
    scen = example.scenarios.frontier
    assert [s.name for s in scen] == [s["nome"] for s in lc["EF_SCENARI"]]
    for s, ls in zip(scen, lc["EF_SCENARI"], strict=True):
        assert {k: ("all" if v == "tutto" else v) for k, v in ls.get("da", {}).items()} == s.sell
        assert s.buy == ls["a"] and s.new_money == ls.get("denaro_nuovo", 0.0)
    bl = example.model.black_litterman
    assert (
        example.ticker_of(bl.benchmark or "") == reference["meta"]["model_config"]["bl_benchmark"]
    )


def test_parametric_stress_scenarios_match_legacy(
    example: AppConfig, reference: dict[str, Any]
) -> None:
    lc = reference["legacy_config"]
    param = example.model.stress.parametric
    assert len(param) == len(lc["ST_SCENARI_PARAMETRICI"])
    for s, (_, ls) in zip(param, lc["ST_SCENARI_PARAMETRICI"].items(), strict=True):
        assert (s.market_shock, s.rate_shock_bps, s.extra) == (
            ls["shock_mercato"],
            ls["shock_tassi_bps"],
            ls.get("extra", {}),
        )
        factor = ls.get("fattore")
        assert (
            (s.factor.ticker, s.factor.shock) == (factor["ticker"], factor["shock"])
            if (factor)
            else s.factor is None
        )


def test_model_section_matches_defaults(example: AppConfig) -> None:
    """The example spells every model value out; they equal the engine defaults."""
    assert example.model == AppConfig().model.model_copy(
        update={"black_litterman": example.model.black_litterman, "stress": example.model.stress}
    )
    assert example.model.black_litterman.model_copy(update={"benchmark": None}) == (
        AppConfig().model.black_litterman
    )
    assert example.model.stress.model_copy(update={"parametric": []}) == AppConfig().model.stress
