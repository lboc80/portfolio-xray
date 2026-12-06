from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from portfolio_analyzer.config import AppConfig
from portfolio_analyzer.config.loader import load_config_dict
from portfolio_analyzer.config.models import GenericCsvMapping
from portfolio_analyzer.importers import (
    DirectaImporter,
    ExportParseError,
    GenericCsvImporter,
    load_portfolio,
    select_importer,
)
from portfolio_analyzer.importers.generic_csv import parse_number

LAYOUT_A = GenericCsvMapping(
    separator=",",
    decimal=".",
    thousands=None,
    columns={
        "isin": "ISIN",
        "name": "Description",
        "quantity": "Units",
        "value": "Market Value",
        "price": "Last",
        "currency": "Ccy",
        "symbol": "Symbol",
    },
    total_value_field="Total",
    extraction_date_field="As of",
    date_format="%d.%m.%Y",
)
TEXT_A = """Account,Demo
Total,12500.50
As of,30.06.2025

Symbol,Description,ISIN,Units,Last,Market Value,Ccy
EUNL,iShares Core MSCI World,IE00B4L5Y983,100,98.42,9842.00,EUR
XEON,Xtrackers Overnight,LU0290358497,10,143.25,1432.50,EUR
,Cash line without ISIN,,0,,1226.00,EUR
"""

LAYOUT_B = GenericCsvMapping(
    separator=";",
    decimal=",",
    thousands=".",
    encoding="latin-1",
    columns={
        "isin": "Codice ISIN",
        "quantity": "Quantità",
        "value": "Controvalore",
        "average_cost": "PMC",
    },
)
TEXT_B = """Codice ISIN;Quantità;Controvalore;PMC
IE00B4L5Y983;1.000;98.420,00;84,10
IT0005547408;8.000;8.108,00;100,00
"""


def test_layout_a_with_header_lines() -> None:
    imp = GenericCsvImporter(LAYOUT_A)
    assert imp.sniff(TEXT_A)
    pf = imp.parse(TEXT_A)
    assert pf.source == "generic_csv"
    assert [p.isin for p in pf] == ["IE00B4L5Y983", "LU0290358497"]  # blank-ISIN line skipped
    assert pf.total_value == 12500.5 and pf.cash == pytest.approx(1226.0)
    assert pf.extraction_date == datetime(2025, 6, 30)
    p = pf.positions[0]
    assert (p.name, p.quantity, p.price, p.value, p.symbol) == (
        "iShares Core MSCI World",
        100.0,
        98.42,
        9842.0,
        "EUNL",
    )
    assert p.average_cost is None and p.currency == "EUR"


def test_layout_b_italian_numbers_without_totals() -> None:
    imp = GenericCsvImporter(LAYOUT_B)
    pf = imp.parse(TEXT_B)
    assert pf.total_value == pytest.approx(106528.0) and pf.cash == 0.0
    assert pf.extraction_date is None
    assert pf.positions[0].quantity == 1000.0 and pf.positions[0].average_cost == 84.10
    assert pf.positions[1].name == "IT0005547408"  # no name column: ISIN as name


def test_parse_number_and_errors() -> None:
    assert parse_number("1.234,56", decimal=",", thousands=".") == 1234.56
    assert parse_number("1,234.56", thousands=",") == 1234.56
    assert parse_number(" 12 EUR ") == 12.0 and parse_number("") == 0.0
    with pytest.raises(ExportParseError, match="cannot parse number"):
        parse_number("abc")
    with pytest.raises(ExportParseError, match="header row"):
        GenericCsvImporter(LAYOUT_A).parse("a,b\n1,2\n")
    assert not GenericCsvImporter(LAYOUT_A).sniff(TEXT_B)


def test_registry_auto_detection(
    tmp_path: Path, examples_dir: Path, example_config: AppConfig
) -> None:
    directa_text = (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8-sig")
    assert isinstance(select_importer(directa_text, example_config), DirectaImporter)
    with pytest.raises(ExportParseError, match="no importer recognises"):
        select_importer(TEXT_A, example_config)
    cfg = load_config_dict({"portfolio": {"generic_csv": LAYOUT_A.model_dump()}}).config
    assert isinstance(select_importer(TEXT_A, cfg), GenericCsvImporter)
    assert isinstance(select_importer(directa_text, cfg), DirectaImporter)
    p = tmp_path / "export.csv"
    p.write_text(TEXT_A, encoding="utf-8")
    assert len(load_portfolio(p, cfg)) == 2
    assert len(load_portfolio(examples_dir / "example_portfolio.csv", cfg)) == 9


def test_registry_explicit_choice(tmp_path: Path) -> None:
    cfg = load_config_dict(
        {"portfolio": {"importer": "generic_csv", "generic_csv": LAYOUT_B.model_dump()}}
    ).config
    p = tmp_path / "export.csv"
    p.write_bytes(TEXT_B.encode("latin-1"))
    pf = load_portfolio(p, cfg)
    assert pf.source == "generic_csv" and len(pf) == 2
    missing = load_config_dict({"portfolio": {"importer": "generic_csv"}}).config
    with pytest.raises(ExportParseError, match="mapping missing"):
        select_importer(TEXT_B, missing)
    directa_only = load_config_dict({"portfolio": {"importer": "directa"}}).config
    with pytest.raises(ExportParseError, match="cannot decode"):
        load_portfolio(p, directa_only)
    p.write_text(TEXT_B, encoding="utf-8")
    with pytest.raises(ExportParseError, match="not a Directa export"):
        load_portfolio(p, directa_only)
