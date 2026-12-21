"""The portfolio-xray input format: CSV, JSON and YAML, and what the example holds."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from portfolio_xray.config import AppConfig
from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.importers import ExportParseError, InputDocument, StandardImporter
from portfolio_xray.importers.standard import FIELDS, REQUIRED_COLUMNS, detect_format
from portfolio_xray.portfolio import (
    InstrumentType,
    UnknownInstrumentError,
    bond_values,
    classify,
    derive_bounds,
    fund_values,
    fund_weights,
    mark_to_market,
)

HEADER = ";".join(FIELDS)
ROW = "WORLD FUND;EUNL;IE00B4L5Y983;10.5;0.3;100;900;1050;150;16.67;3;9;10.4;10.6;EUR"


def parse(text: str, filename: str | None = None) -> Any:
    return StandardImporter().parse(text, filename)


# ------------------------------------------------------------------ the example
@pytest.mark.parametrize("suffix", ["csv", "json", "yaml"])
def test_the_three_example_files_hold_the_same_portfolio(examples_dir: Path, suffix: str) -> None:
    reference = StandardImporter().load(examples_dir / "example_portfolio.csv")
    other = StandardImporter().load(examples_dir / f"example_portfolio.{suffix}")
    assert other == reference
    assert reference.label == "Example portfolio" and len(reference) == 9


def test_example_matches_the_legacy_context(
    examples_dir: Path, example_config: AppConfig, reference: dict[str, Any], by_ticker: Any
) -> None:
    raw = StandardImporter().load(examples_dir / "example_portfolio.csv")
    assert raw.source == "standard" and all(
        p.instrument_type is InstrumentType.UNKNOWN for p in raw
    )
    diagnostics = Diagnostics()
    pf = classify(raw, example_config, diagnostics)
    ref = reference["portfolio"]
    assert pf.total_value == pytest.approx(ref["total_value"])
    assert pf.cash == pytest.approx(ref["cash"])
    assert pf.extraction_date == datetime(2025, 6, 30, 12, 0, 0)
    assert pf.extraction_date.strftime("%Y/%m/%d %H:%M:%S") == ref["extraction_date"]
    assert by_ticker(fund_values(pf)) == ref["etf_values"]
    assert list(by_ticker(fund_values(pf))) == list(ref["etf_values"])  # same order too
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
    assert pf.bonds[0].quantity == 8000 and example_config.bonds[0].nominal == 8000


def test_unknown_isin_policy(examples_dir: Path, example_config: AppConfig) -> None:
    text = (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8")
    extra = "SOME OTHER FUND;XXXX;IE00B0M62Q58;10;0;100;1000;1000;0;0;0;10;9.99;10.01;EUR\n"
    text = text.replace("BTP VALORE", extra + "BTP VALORE")
    pf = parse(text)
    with pytest.raises(UnknownInstrumentError, match="IE00B0M62Q58"):
        classify(pf, example_config)
    lenient = example_config.model_copy(
        update={"portfolio": example_config.portfolio.model_copy(update={"unknown_isin": "warn"})}
    )
    d = Diagnostics()
    classified = classify(pf, lenient, d)
    assert [p.isin for p in classified.unknown] == ["IE00B0M62Q58"]
    assert d.has("unknown_instruments") and classified.cash == pytest.approx(2603.10)


def test_mark_to_market_rules(examples_dir: Path, example_config: AppConfig) -> None:
    pf = classify(StandardImporter().load(examples_dir / "example_portfolio.csv"), example_config)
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


# ------------------------------------------------------------------------- CSV
def test_csv_with_label_timestamp_and_cash() -> None:
    pf = parse(
        "\n".join(["portfolio nr 3;;;", "2026-12-21T10:30:00Z", HEADER, ROW, "CASH;;;;;;;250.5"])
    )
    assert pf.label == "portfolio nr 3"
    assert pf.extraction_date == datetime(2026, 12, 21, 10, 30)
    assert pf.cash == 250.5 and pf.total_value == 1300.5
    p = pf.positions[0]
    assert (p.isin, p.name, p.symbol, p.quantity, p.price, p.average_cost, p.value) == (
        "IE00B4L5Y983",
        "WORLD FUND",
        "EUNL",
        100.0,
        10.5,
        9.0,
        1050.0,
    )


def test_csv_without_label_and_optional_columns_in_any_order() -> None:
    header = "isin;quantity;avg_cost;instrument;price;market_value;load_value;currency"
    pf = parse("\n".join(["2026-12-21T10:30:00+01:00", header, "ie00b4l5y983;10;9;;;;;eur"]))
    assert pf.label is None
    assert pf.extraction_date == datetime(2026, 12, 21, 9, 30)  # turned into UTC
    p = pf.positions[0]
    assert (p.name, p.currency, p.value, p.price, p.symbol) == (
        "IE00B4L5Y983",
        "EUR",
        0.0,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        (f"my portfolio\n{HEADER}\n{ROW}", "line 2: expected the extraction time"),
        (f"2026-12-21T10:30:00Z\n{HEADER}", "at least 1 item"),
        ("2026-12-21T10:30:00Z\nisin;quantity\nIE00B4L5Y983;1", "missing columns instrument"),
        (f"2026-12-21T10:30:00Z\n{HEADER};colour\n{ROW};red", "unknown columns 'colour'"),
        (f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW.replace('10.5', '10,5')}", "dot for the decimals"),
        (f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW.replace(';100;', ';0;')}", "line 3, quantity"),
        (
            f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW.replace(';9;', ';;')}",
            "line 3, avg_cost: is required",
        ),
        (
            f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW.replace('IE00B4L5Y983', 'XX1')}",
            "not a valid ISIN",
        ),
        (f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW}\n{ROW}", "more than once: IE00B4L5Y983"),
        (f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW};extra", "more cells than columns"),
    ],
)
def test_csv_errors_say_what_and_where(text: str, message: str) -> None:
    with pytest.raises(ExportParseError, match=message):
        parse(text, "portfolio.csv")


def test_required_columns() -> None:
    assert REQUIRED_COLUMNS == (
        "instrument",
        "isin",
        "price",
        "quantity",
        "load_value",
        "market_value",
        "avg_cost",
        "currency",
    )


# ------------------------------------------------------------------ JSON, YAML
DATA: dict[str, Any] = {
    "label": "portfolio nr 3",
    "extracted_at": "2026-12-21T10:30:00Z",
    "cash": 100,
    "positions": [
        {"instrument": "WORLD FUND", "isin": "IE00B4L5Y983", "quantity": 10, "avg_cost": 9},
    ],
}


@pytest.mark.parametrize(
    ("text", "filename"),
    [
        (json.dumps(DATA), "p.json"),
        (yaml.safe_dump(DATA), "p.yaml"),
        (yaml.safe_dump(DATA), "p.yml"),
        (json.dumps(DATA), None),
        (yaml.safe_dump(DATA), None),
    ],
)
def test_json_and_yaml(text: str, filename: str | None) -> None:
    pf = parse(text, filename)
    assert pf.label == "portfolio nr 3" and pf.cash == 100.0
    assert pf.extraction_date == datetime(2026, 12, 21, 10, 30)
    assert pf.positions[0].value == 0.0  # no market value: valued from the market


def test_yaml_with_an_unquoted_timestamp() -> None:
    text = (
        "extracted_at: 2026-12-21 10:30:00Z\n"
        "positions:\n  - {isin: IE00B4L5Y983, quantity: 1, avg_cost: 2}\n"
    )
    assert parse(text, "p.yaml").extraction_date == datetime(2026, 12, 21, 10, 30)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"positions": DATA["positions"]}, "extracted_at: is required"),
        ({**DATA, "positions": [{"isin": "IE00B4L5Y983", "quantity": 1}]}, "position 1, avg_cost"),
        ({**DATA, "colour": "red"}, "colour: Extra inputs are not permitted"),
        ({**DATA, "positions": []}, "at least 1 item"),
    ],
)
def test_json_errors_say_what_and_where(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ExportParseError, match=message):
        parse(json.dumps(data), "p.json")


def test_files_that_are_not_documents() -> None:
    with pytest.raises(ExportParseError, match="not valid JSON"):
        parse("{nope", "p.json")
    with pytest.raises(ExportParseError, match="must hold an object"):
        parse("- 1\n- 2\n", "p.yaml")


def test_format_detection() -> None:
    assert detect_format("x", "a.JSON") == "json"
    assert detect_format("x", "a.txt") == "csv"
    assert detect_format('  {"a": 1}') == "json"
    assert detect_format("label: x\nextracted_at: 2026-01-01T00:00:00Z\n") == "yaml"
    assert detect_format("2026-01-01T00:00:00Z\ninstrument;isin\n") == "csv"


def test_writing_round_trips(examples_dir: Path) -> None:
    text = (examples_dir / "example_portfolio.json").read_text(encoding="utf-8")
    document = InputDocument.model_validate(json.loads(text))
    assert document.to_json() == text
    assert document.to_csv() == (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8")
    assert document.to_yaml() == (examples_dir / "example_portfolio.yaml").read_text(
        encoding="utf-8"
    )


def test_sniff() -> None:
    assert StandardImporter().sniff(f"2026-12-21T10:30:00Z\n{HEADER}\n{ROW}")
    assert not StandardImporter().sniff("Strumento;Isin\nx;y")
