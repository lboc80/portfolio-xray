"""Bond terms inferred from OpenFIGI's description and the broker's line."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from portfolio_analyzer.config import AppConfig, load_config
from portfolio_analyzer.config.draft import render_draft
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.instruments.bonds import btp_query, infer_bond, parse_description
from portfolio_analyzer.instruments.resolver import IsinResolver
from portfolio_analyzer.portfolio.infer import complete_config
from portfolio_analyzer.portfolio.schema import Portfolio, Position
from portfolio_analyzer.testing.openfigi_fake import FakeOpenFigi

AS_OF = date(2026, 1, 1)
ITALIAN, FOREIGN, LOYALTY, ETF = "IT0000000015", "XS0000000019", "IT0000000023", "IE0000000009"


def position(
    isin: str, name: str, *, quantity: float = 8000, price: float | None = 101.35, **other: object
) -> Position:
    value = quantity * (price if price is not None else 100.0) / 100.0
    return Position(isin=isin, name=name, quantity=quantity, value=value, price=price, **other)


@pytest.mark.parametrize(
    ("text", "coupon", "maturity", "variable"),
    [
        ("BTPS 3.25 06/13/27 VALR", 3.25, date(2027, 6, 13), False),
        ("DBR 0 08/15/29", 0.0, date(2029, 8, 15), False),
        ("CABKSM V5.375 11/14/30 EMTN", 5.375, date(2030, 11, 14), True),
        ("RAGB 2.1 09/20/17", 2.1, date(2117, 9, 20), False),
    ],
)
def test_coupon_and_maturity_are_read(
    text: str, coupon: float, maturity: date, variable: bool
) -> None:
    found = parse_description(text, AS_OF)
    assert found is not None
    assert (found.coupon_pct, found.maturity, found.variable) == (coupon, maturity, variable)


@pytest.mark.parametrize(
    "text", ["ISPIM F 06/28/27 GMTN", "ISPIM V0 01/25/27", "UCGIM 4.45 PERP", "EUNL"]
)
def test_floaters_perpetuals_and_tickers_are_not_guessed(text: str) -> None:
    assert parse_description(text, AS_OF) is None


def test_the_maturity_month_is_read_from_a_btp_name() -> None:
    query = btp_query("BTP VALORE SC MAR32 EUR CUM")
    assert query is not None
    assert (query.first, query.last, query.tag) == (date(2032, 3, 1), date(2032, 3, 31), "VALR")
    listed = ["BTPS 1.65 03/01/32", "BTPS 2.6 03/10/32 VALR"]
    assert query.pick(listed, AS_OF) == "BTPS 2.6 03/10/32 VALR"
    plain = btp_query("BTP 1,65% MZ32")
    assert plain is not None and plain.pick(listed, AS_OF) == "BTPS 1.65 03/01/32"
    assert plain.pick(["BTPS 1.65 03/01/32", "BTPS 2 03/15/32"], AS_OF) is None  # ambiguous
    assert btp_query("BUND 2,2% FEB34") is None
    assert btp_query("BTP PIU SC FB33 CUM") is None
    assert btp_query("BTP FUTURA NV33") is None


def test_the_nominal_is_read_from_the_line_or_the_bond_is_left() -> None:
    found = parse_description("BTPS 2 06/13/27", AS_OF)
    assert found is not None
    line = position(ITALIAN, "BTP")
    bond = infer_bond(line, found)
    assert bond is not None and bond.nominal == pytest.approx(8000)
    # pieces instead of nominal: the price per 100 still gives it
    pieces = Position(isin=ITALIAN, name="BTP", quantity=8, value=8108, price=101.35)
    assert infer_bond(pieces, found).nominal == pytest.approx(8000)  # type: ignore[union-attr]
    unpriced = Position(isin=ITALIAN, name="BTP", quantity=8, value=8108)
    assert infer_bond(unpriced, found) is None


def complete(*positions: Position) -> tuple[AppConfig, Diagnostics, FakeOpenFigi]:
    def bond(ticker: str) -> list[dict[str, object]]:
        return [{"ticker": ticker, "exchCode": "MOT", "marketSector": "Govt"}]

    fake = FakeOpenFigi(
        listings={
            ITALIAN: bond("BTPS 3.25 06/13/27 VALR"),
            FOREIGN: [{"ticker": "AAPL 1.25 08/20/30", "marketSector": "Corp"}],
            ETF: [{"ticker": "IGLO", "exchCode": "GY", "marketSector": "Equity"}],
            "BTPS": bond("BTPS 2.6 03/10/32 VALR"),
        }
    )
    config, diagnostics = AppConfig(), Diagnostics()
    resolver = IsinResolver(config.sources.openfigi, diagnostics=diagnostics, post=fake.post)
    portfolio = Portfolio.from_positions(
        list(positions), extraction_date=datetime(2026, 1, 1, 12, 0)
    )
    return complete_config(config, portfolio, resolver, diagnostics), diagnostics, fake


def test_italian_and_foreign_bonds_are_inferred() -> None:
    done, diagnostics, _ = complete(
        position(ITALIAN, "BTP VALORE SC GIU27"),
        position(FOREIGN, "APPLE 1,25% AG30", price=90.0, currency="USD"),
        position(LOYALTY, "BTP VALORE SC MAR32 CUM", price=100.0),
        position(ETF, "ISHARES GOVT BOND UCITS ETF", quantity=10, price=98.0),
    )
    assert {b.isin: (b.coupon_pct, b.coupon_freq) for b in done.bonds} == {
        ITALIAN: (3.25, 4),
        FOREIGN: (1.25, 1),
        LOYALTY: (2.6, 4),
    }
    assert set(done.instruments) == {ETF}  # a bond fund is a fund, whatever its name says
    assert diagnostics.has("bond_step_up_approximate")
    assert diagnostics.has("bond_foreign_currency")
    assert not diagnostics.has("bond_not_configured")


def test_an_unknown_bond_is_left_out() -> None:
    done, diagnostics, _ = complete(position("IT0000000031", "BOT 12/02/27"))
    assert done.bonds == []
    assert diagnostics.has("bond_not_configured")


def test_the_draft_keeps_the_inferred_bonds(tmp_path: Path) -> None:
    done, diagnostics, _ = complete(position(ITALIAN, "BTP VALORE SC GIU27"))
    draft = tmp_path / "draft.yaml"
    draft.write_text(render_draft(done, {}, diagnostics, "export.csv"), encoding="utf-8")
    assert load_config(draft).config.bonds == done.bonds
