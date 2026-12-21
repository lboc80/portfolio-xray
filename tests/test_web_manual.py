"""Typed positions: the checks and the file they become."""

from __future__ import annotations

from datetime import datetime

import pytest

from portfolio_xray.importers import StandardImporter
from portfolio_xray.web.manual import Row, RowError, check, to_csv


def test_blank_rows_are_dropped_and_isins_put_in_capitals() -> None:
    rows, errors = check(
        [Row(), Row(" ie00b4l5y983 ", "  World   fund ", "10", "100.5"), Row(name="  ")]
    )
    assert errors == []
    assert rows == [Row("IE00B4L5Y983", "World fund", "10", "100.5")]


def test_nothing_typed_is_an_error() -> None:
    assert check([Row(), Row()]) == ([], [RowError("empty")])


@pytest.mark.parametrize(
    "isin", ["", "IE00B4L5Y98", "IE00B4L5Y9831", "1E00B4L5Y983", "IE00B4L5Y98X"]
)
def test_an_isin_must_have_the_shape_of_one(isin: str) -> None:
    _, errors = check([Row(isin, "", "1", "1")])
    assert errors == [RowError("isin", 1)]


@pytest.mark.parametrize("number", ["", "0", "-3", "abc", "nan", "inf", "1.2.3"])
def test_quantity_and_cost_must_be_numbers_above_zero(number: str) -> None:
    _, errors = check([Row("IE00B4L5Y983", "", number, number)])
    assert errors == [RowError("quantity", 1), RowError("cost", 1)]


def test_errors_say_which_row_and_catch_repeated_isins() -> None:
    _, errors = check([Row("IE00B4L5Y983", "", "1", "1"), Row("IE00B4L5Y983", "", "1", "x")])
    assert errors == [RowError("duplicate", 2), RowError("cost", 2)]


def test_too_many_rows_are_refused() -> None:
    row = Row("IE00B4L5Y983", "", "1", "1")
    assert check([row] * 201)[1] == [RowError("too_many")]


def test_a_comma_can_mark_the_decimals() -> None:
    rows, errors = check([Row("IE00B4L5Y983", "", "2,5", "10,25")])
    assert errors == []
    portfolio = StandardImporter().parse(to_csv(rows))
    assert (portfolio.positions[0].quantity, portfolio.positions[0].average_cost) == (2.5, 10.25)


def test_the_importer_reads_back_what_was_typed() -> None:
    rows, errors = check(
        [
            Row("IE00B4L5Y983", 'Fund; "A", Inc', "10", "100"),
            Row("IT0005547408", "", "5000", "101.5"),
        ]
    )
    assert errors == []
    portfolio = StandardImporter().parse(to_csv(rows))
    assert [(p.isin, p.name, p.quantity, p.average_cost, p.value) for p in portfolio.positions] == [
        ("IE00B4L5Y983", 'Fund; "A", Inc', 10.0, 100.0, 0.0),  # no value: the market gives it
        ("IT0005547408", "IT0005547408", 5000.0, 101.5, 0.0),
    ]


def test_the_file_is_in_the_portfolio_xray_format() -> None:
    rows, _ = check([Row("IE00B4L5Y983", "World", "10", "100")])
    text = to_csv(rows, now=datetime(2026, 12, 21, 10, 30))
    lines = text.splitlines()
    assert lines[0] == "2026-12-21T10:30:00Z"
    assert lines[1].startswith("instrument;ticker;isin;price;")
    portfolio = StandardImporter().parse(text)
    assert portfolio.extraction_date == datetime(2026, 12, 21, 10, 30)
    assert portfolio.label is None and portfolio.cash == 0.0
