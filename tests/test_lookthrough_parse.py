"""Issuer holdings files → :class:`HoldingsTable` (synthetic EN/IT/DE tables and
the issuer fakes)."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.lookthrough.parse import (
    find_column,
    parse_holdings_table,
    parse_number,
    read_raw_table,
)
from portfolio_analyzer.testing.holdings_universe import fund_constituents
from portfolio_analyzer.testing.issuer_fakes import (
    render_ishares_csv,
    render_ssga_xlsx,
    render_xtrackers_xlsx,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4,95", 4.95),
        ("4.95", 4.95),
        ("1,234.5", 1234.5),
        ("1.234,5", 1234.5),
        ("4.95%", 4.95),
        (" 1 234,5 ", 1234.5),
        (0.0495, 0.0495),
        (np.float64(2.0), 2.0),
        (7, 7.0),
    ],
)
def test_parse_number(raw: object, expected: float) -> None:
    assert parse_number(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", [None, "", "-", "--", "abc", "1,2,3x"])
def test_parse_number_unreadable_is_nan(raw: object) -> None:
    assert np.isnan(parse_number(raw))


def test_find_column_prefers_the_first_match_and_honours_exclusions() -> None:
    headers = ["Ticker", "Name", "Weight (%)", "Notional Value"]
    assert find_column(headers, ("name",), exclude=("ticker",)) == 1
    assert find_column(headers, ("weight",), exclude=("notional",)) == 2
    assert find_column(headers, ("isin",)) is None


def _table(rows: list[list[object]]) -> pd.DataFrame:
    width = max(len(r) for r in rows)
    return pd.DataFrame([[*r, *([None] * (width - len(r)))] for r in rows])


def test_english_table_with_preamble_and_cash_row() -> None:
    raw = _table(
        [
            ["Fund Holdings as of", "27-Jun-2025", "", ""],
            ["", "", "", ""],
            ["Name", "Sector", "Asset Class", "Weight (%)", "Location"],
            ["APPLE INC", "Information Technology", "Equity", "6.0", "United States"],
            ["NESTLE SA", "Consumer Staples", "Equity", "4.0", "Switzerland"],
            ["USD CASH", "Cash and/or Derivatives", "Cash", "1.0", "United States"],
        ]
    )
    table = parse_holdings_table(raw).frame
    assert list(table.columns) == ["name", "isin", "country", "sector", "weight"]
    assert table["name"].tolist() == ["APPLE INC", "NESTLE SA"]  # cash filtered out
    assert table["weight"].sum() == pytest.approx(100.0)
    assert table["weight"].tolist() == pytest.approx([60.0, 40.0])
    assert table["country"].tolist() == ["United States", "Switzerland"]
    assert table["sector"].tolist() == ["Information Technology", "Consumer Staples"]


def test_italian_table_with_comma_decimals() -> None:
    raw = _table(
        [
            ["Nome", "ISIN", "Paese", "Settore", "Peso"],
            ["SIEMENS AG", "DE0007236101", "Germania", "Prodotti industriali", "2,5%"],
            ["TOTAL SE", "FR0000120271", "Francia", "Energia", "1,5%"],
            ["ENI SPA", "IT0003132476", "Italia", "Sconosciuto", "1,0%"],
        ]
    )
    table = parse_holdings_table(raw).frame
    assert table["country"].tolist() == ["Germany", "France", "Italy"]
    assert table["sector"].tolist() == ["Industrials", "Energy", "n/a"]
    assert table["isin"].tolist() == ["DE0007236101", "FR0000120271", "IT0003132476"]
    assert table["weight"].sum() == pytest.approx(100.0)


def test_german_headers_and_fractional_weights() -> None:
    raw = _table(
        [
            ["Bezeichnung", "Gewichtung", "Land", "Sektor"],
            ["SAP SE", "0,6", "DE", "Technology"],
            ["BASF SE", "0,4", "DE", "Materials"],
        ]
    )
    table = parse_holdings_table(raw).frame
    assert table["weight"].tolist() == pytest.approx([60.0, 40.0])
    assert table["country"].tolist() == ["Germany", "Germany"]
    assert table["sector"].tolist() == ["Information Technology", "Materials"]


def test_missing_optional_columns_give_empty_or_unknown_values() -> None:
    raw = _table([["Name", "Weight"], ["A CO", "1"], ["B CO", "3"]])
    table = parse_holdings_table(raw).frame
    assert table["isin"].tolist() == ["", ""]
    assert table["country"].tolist() == ["n/a", "n/a"]
    assert table["sector"].tolist() == ["n/a", "n/a"]


def test_header_not_found_and_empty_weights_fail_loudly() -> None:
    with pytest.raises(ValueError, match="header"):
        parse_holdings_table(_table([["foo", "bar"], [1, 2]]))
    with pytest.raises(ValueError, match="positive weight"):
        parse_holdings_table(_table([["Name", "Weight"], ["A", "0"], ["B", "-"]]))


def test_equity_filter_is_skipped_when_no_row_is_equity() -> None:
    raw = _table(
        [
            ["Name", "Asset Class", "Weight"],
            ["ABC", "Fixed income", "1"],
            ["DEF", "Fixed income", "1"],
        ]
    )
    assert len(parse_holdings_table(raw)) == 2


def test_read_raw_table_sniffs_the_csv_separator() -> None:
    semi = b"Name;Weight\nA;1,5\nB;2,5\n"
    comma = b"Name,Weight\nA,1.5\nB,2.5\n"
    assert read_raw_table(semi, "x.csv").iloc[1].tolist() == ["A", "1,5"]
    assert read_raw_table(comma, "x.csv").iloc[1].tolist() == ["A", "1.5"]
    assert len(parse_holdings_table(read_raw_table(semi, "x.csv"))) == 2


def test_read_raw_table_reads_a_path(tmp_path: Path) -> None:
    path = tmp_path / "h.csv"
    path.write_bytes(b"\xef\xbb\xbfName,Weight\nA,1\n")
    assert read_raw_table(path, "h.csv").iloc[0].tolist() == ["Name", "Weight"]


# ---------------------------------------------------------- issuer fakes
def test_ishares_csv() -> None:
    raw = render_ishares_csv("world")
    table = parse_holdings_table(read_raw_table(raw, "h.csv")).frame
    assert table["weight"].sum() == pytest.approx(100.0)
    assert len(table) == len(fund_constituents("world"))  # cash and futures filtered out
    assert "APPLE INC" in set(table["name"])
    assert (table["country"] == "United States").sum() > 0
    assert not set(table["country"]) & {"Stati Uniti"}


@pytest.mark.parametrize("locale", ["ITA/ITA", "GBR/ENG"])
def test_xtrackers_xlsx_in_both_locales(locale: str) -> None:
    raw = render_xtrackers_xlsx("europe", locale)
    table = parse_holdings_table(read_raw_table(raw, "h.xlsx")).frame
    assert table["weight"].sum() == pytest.approx(100.0)
    assert len(table) == len(fund_constituents("europe"))
    assert "Germany" in set(table["country"])  # long Italian names and ISO codes both map
    assert "Information Technology" in set(table["sector"])


def test_ssga_xlsx_keeps_the_cash_row_without_an_asset_class_column() -> None:
    raw = render_ssga_xlsx("em")
    table = parse_holdings_table(read_raw_table(raw, "h.xlsx")).frame
    assert table["weight"].sum() == pytest.approx(100.0)
    assert len(table) == len(fund_constituents("em")) + 1
    assert "China" in set(table["country"])


# ------------------------------------------------- oracle (legacy, local only)
@pytest.fixture(scope="module")
def legacy(repo_root: object) -> ModuleType:
    import importlib.util

    path = Path(str(repo_root)) / "legacy" / "portfolio_full_suite_analysis.py"
    if not path.exists():
        pytest.skip("legacy/ is local only, not in the repo")
    spec = importlib.util.spec_from_file_location("legacy_suite", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_port_equals_the_legacy_parser_on_every_issuer_file(legacy: ModuleType) -> None:
    files = [
        (render_ishares_csv("world"), "h.csv"),
        (render_ishares_csv("em"), "h.csv"),
        (render_xtrackers_xlsx("europe", "ITA/ITA"), "h.xlsx"),
        (render_xtrackers_xlsx("europe", "GBR/ENG"), "h.xlsx"),
        (render_ssga_xlsx("em"), "h.xlsx"),
    ]
    for raw, name in files:
        old = legacy._parse_tabella_holdings(legacy._leggi_file_holdings(raw, name))
        new = parse_holdings_table(read_raw_table(raw, name)).frame
        assert len(old) == len(new)
        assert old["nome"].tolist() == new["name"].tolist()
        assert old["isin"].tolist() == new["isin"].tolist()
        assert old["peso"].to_numpy() == pytest.approx(new["weight"].to_numpy(), rel=1e-12)
