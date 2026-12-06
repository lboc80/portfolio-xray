from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from portfolio_analyzer.config import AppConfig
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.importers import DirectaImporter, ExportParseError
from portfolio_analyzer.importers.directa import parse_it_number
from portfolio_analyzer.portfolio import (
    InstrumentType,
    UnknownInstrumentError,
    bond_values,
    classify,
    derive_bounds,
    fund_values,
    fund_weights,
    mark_to_market,
)


def test_parse_it_number() -> None:
    assert parse_it_number("1.234,56") == 1234.56
    assert parse_it_number("124000,00") == 124000.0
    assert parse_it_number(" 7,120 ") == 7.12
    assert parse_it_number("") == 0.0


def test_example_export_matches_the_legacy_context(
    examples_dir: Path, example_config: AppConfig, reference: dict[str, Any], by_ticker: Any
) -> None:
    importer = DirectaImporter()
    text = (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8-sig")
    assert importer.sniff(text)
    raw = importer.load(examples_dir / "example_portfolio.csv")
    assert raw.source == "directa" and all(p.instrument_type is InstrumentType.UNKNOWN for p in raw)
    diagnostics = Diagnostics()
    pf = classify(raw, example_config, diagnostics)
    ref = reference["portfolio"]
    assert pf.total_value == ref["total_value"]
    assert pf.cash == pytest.approx(ref["cash"])
    assert pf.extraction_date == datetime(2025, 6, 30, 12, 0, 0)
    assert pf.extraction_date.strftime("%Y/%m/%d %H:%M:%S") == ref["extraction_date"]
    assert by_ticker(fund_values(pf)) == ref["etf_values"]  # same order too
    assert list(by_ticker(fund_values(pf))) == list(ref["etf_values"])
    assert bond_values(pf) == ref["bond_values"]
    assert {p.isin: p.price for p in pf.bonds} == ref["bond_prices"]
    for p in pf.funds:
        leg = ref["etf_positions"][example_config.ticker_of(p.isin)]
        assert (p.quantity, p.average_cost, p.price, p.value) == (
            leg["quote"],
            leg["pmc"],
            leg["prezzo"],
            leg["val"],
        )
    assert pf.unknown == () and ref["unknown"] == []
    assert diagnostics.codes() == ["cash_residual"]
    weights = by_ticker(fund_weights(fund_values(pf)))
    assert weights == pytest.approx(reference["current_weights"])
    bounds = by_ticker(derive_bounds(fund_values(pf), example_config))
    assert {k: list(v) for k, v in bounds.items()} == reference["bounds"]
    bond = pf.bonds[0]
    assert bond.quantity == 8000 and example_config.bonds[0].nominal == 8000
    # the nominal used by the cash-flow model is the configured one, not the export quantity


def test_unknown_isin_policy(examples_dir: Path, example_config: AppConfig) -> None:
    text = (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8-sig")
    extra = (
        "SOME OTHER FUND;XXXX;IE00B0M62Q58;10,00;0,00;100;1000,00;1000,00;"
        "0,00;0,00;0,00;10,00;9,99;10,01;EUR\r\n"
    )
    text = text.replace("Valore portafoglio : 124000,00€", "Valore portafoglio : 125000,00€")
    text = text.replace("BTP VALORE", extra + "BTP VALORE")
    pf = DirectaImporter().parse(text)
    with pytest.raises(UnknownInstrumentError, match="IE00B0M62Q58"):
        classify(pf, example_config)
    lenient = example_config.model_copy(
        update={"portfolio": example_config.portfolio.model_copy(update={"unknown_isin": "warn"})}
    )
    d = Diagnostics()
    classified = classify(pf, lenient, d)
    assert [p.isin for p in classified.unknown] == ["IE00B0M62Q58"]
    assert d.has("unknown_instruments") and classified.cash == pytest.approx(2603.10)


def test_missing_total_and_malformed_files() -> None:
    header = (
        "Strumento;Ticker;Isin;Prezzo;Trend %;Quantita;Valore di carico;Valore attuale;"
        "Gain/Loss €;Gain/Loss %;Gain/Loss € Intraday;Prezzo medio;Bid;Ask;Divisa"
    )
    row = "FUND;F;IE00B4L5Y983;10,00;0,0;100;900,00;1000,00;100,00;11,11;0,00;9,00;9,99;10,01;EUR"
    pf = DirectaImporter().parse(
        "\n".join(["Portafoglio : TOTALE", "", header, row, ";;;;;;900,00;1000,00;;;;;;;"])
    )
    assert pf.total_value == 1000.0 and pf.cash == 0.0 and pf.extraction_date is None
    assert pf.positions[0].symbol == "F" and pf.positions[0].average_cost == 9.0
    with pytest.raises(ExportParseError, match="not a Directa export"):
        DirectaImporter().parse("a;b;c\n1;2;3\n")
    with pytest.raises(ExportParseError, match="Quantita"):
        DirectaImporter().parse("Strumento;Isin;Valore attuale\nx;IE00B4L5Y983;1,00\n")
    assert not DirectaImporter().sniff("isin,quantity\nIE00B4L5Y983,1\n")


def test_derive_bounds_dynamic_modes(example_config: AppConfig) -> None:
    # The money-market fund (LU0290358497) is pinned by default: see the next test.
    cfg = example_config.model_copy(
        update={
            "model": example_config.model.model_copy(update={"money_market_fixed_weight": False})
        }
    )
    values = {"IE00B4L5Y983": 60.0, "LU0290358497": 40.0}
    assert derive_bounds(values, cfg, "weight_pm_5") == {
        "IE00B4L5Y983": (pytest.approx(0.55), pytest.approx(0.65)),
        "LU0290358497": (pytest.approx(0.35), pytest.approx(0.45)),
    }
    assert derive_bounds(values, cfg, "weight_pm_30")["LU0290358497"] == (
        pytest.approx(0.1),
        pytest.approx(0.7),
    )
    assert derive_bounds(values, cfg, "weight_pm")["IE00B4L5Y983"] == (
        pytest.approx(0.55),
        pytest.approx(0.65),
    )
    assert derive_bounds(values, cfg, "weight_rel_30")["IE00B4L5Y983"] == (
        pytest.approx(0.42),
        pytest.approx(0.78),
    )
    assert derive_bounds({"IE00B4L5Y983": 100.0}, cfg, "weight_pm_5") == {
        "IE00B4L5Y983": (0.95, 1.0)
    }
    with pytest.raises(ValueError, match="unknown bounds mode"):
        derive_bounds(values, cfg, "nope")


def test_money_market_weight_is_pinned_in_every_mode(example_config: AppConfig) -> None:
    values = {"IE00B4L5Y983": 60.0, "LU0290358497": 40.0}
    for mode in ("fixed", "weight_pm_5", "weight_pm_30", "weight_pm", "weight_rel_30"):
        got = derive_bounds(values, example_config, mode)
        assert got["LU0290358497"] == (pytest.approx(0.4), pytest.approx(0.4)), mode
    fixed = derive_bounds(values, example_config, "fixed")
    assert fixed["IE00B4L5Y983"] == tuple(example_config.instruments["IE00B4L5Y983"].bounds or ())


def test_mark_to_market_rules(examples_dir: Path, example_config: AppConfig) -> None:
    pf = classify(DirectaImporter().load(examples_dir / "example_portfolio.csv"), example_config)
    world, sector = "IE00B4L5Y983", "IE00B3WJKG14"
    d = Diagnostics()
    values = mark_to_market(
        pf, {world: 98.42 * 1.05, sector: 35.52}, d, {sector: "Yahoo (QDVE.DE)"}
    )
    assert values[world] == round(520 * 98.42 * 1.05, 2)  # within 15 %: market price used
    assert values[sector] == 5920.0  # 20 % off: broker price used
    assert values["LU0290358497"] == 14325.0  # no market price: broker price used
    codes = d.codes()
    assert codes.count("market_price_distrusted") == 1 and codes.count("market_price_missing") == 6
    assert any("Yahoo (QDVE.DE) 35.5200 vs broker 29.6000" in x.message for x in d)
