"""Bond terms read from Borsa Italiana's pages, and how they are used."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import requests

from portfolio_xray.config import AppConfig
from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.instruments.bonds import ListedBond
from portfolio_xray.instruments.borsa_italiana import (
    EUROTLX_URL,
    MOT_URL,
    BorsaItaliana,
    parse_page,
)
from portfolio_xray.instruments.resolver import IsinResolver
from portfolio_xray.pipeline import _reconcile_bonds, infer_configuration
from portfolio_xray.portfolio.infer import complete_config
from portfolio_xray.portfolio.schema import Portfolio, Position
from portfolio_xray.testing.openfigi_fake import FakeOpenFigi, install

TODAY = date(2026, 1, 1)
ISIN, OTHER = "IT0000000015", "XS0000000019"


def page(rows: dict[str, str]) -> str:
    body = "".join(
        f"<tr>\n<td><span><strong>{label}</strong></span></td>\n<td><span>{value}</span></td></tr>"
        for label, value in rows.items()
    )
    # the real pages open with a conditional comment that must not hide the tables
    return f"<!--[if IE]><![endif]--><html><![if !IE]><table>{body}</table></html>"


def mot(**changes: str) -> dict[str, str]:
    rows = {
        "Isin Code": ISIN,
        "Denomination": "Btp Tf 3,45% Mz48 Eur",
        "Bond Structure": "Plain Vanilla",
        "Interest Commencement Date": "17/03/01",
        "Expiry Date": "48/03/01",
        "Coupon Frequency": "Semiannually",
        "Periodic Coupon Rate": "1.725",
        "Annual Coupon Rate": "",
    }
    return rows | {key.replace("_", " "): value for key, value in changes.items()}


def test_a_mot_page_gives_the_terms() -> None:
    assert parse_page(page(mot()), ISIN, TODAY) == ListedBond(
        maturity=date(2048, 3, 1),
        coupon_pct=3.45,
        coupon_freq=2,
        accrual_start=date(2017, 3, 1),
    )


def test_a_eurotlx_full_data_page_gives_the_terms() -> None:
    rows = {
        "Name": "T-Note Usa Fx 4.5% Nov33 Usd",
        "ISIN code": OTHER,
        "Maturity": "11/15/2033",
        "Annual Coupon Rate": "4.50",
        "Coupon frequency": "6 Months",
    }
    assert parse_page(page(rows), OTHER, TODAY) == ListedBond(date(2033, 11, 15), 4.5, 2)


@pytest.mark.parametrize(
    ("name", "structure", "flags"),
    [
        ("Cct-Eu Fr Eur6m+1.05% Apr32 Eur", "Plain Vanilla", (True, False, False)),
        ("Cct-Eu Tv Eur6m+0,8% Ot28 Eur", "Plain Vanilla", (True, False, False)),
        ("Btp Italia Nv28 Eur", "Inflation Linked", (False, True, False)),
        ("Btp Valore Sc Oct28 Eur", "Structured Interest Rate", (False, False, True)),
        ("Btp Tf 3,45% Mz48 Eur", "Plain Vanilla", (False, False, False)),
    ],
)
def test_what_is_not_a_plain_fixed_rate_is_flagged(
    name: str, structure: str, flags: tuple[bool, bool, bool]
) -> None:
    found = parse_page(page(mot(Denomination=name, Bond_Structure=structure)), ISIN, TODAY)
    assert found is not None
    assert (found.variable, found.inflation, found.changing) == flags


@pytest.mark.parametrize("name", ["Bot Zc Jan27 A Eur", "Bund Tf 0% Fb31 Eur"])
def test_a_zero_coupon_bond_needs_no_rate(name: str) -> None:
    rows = mot(Denomination=name, Coupon_Frequency="", Periodic_Coupon_Rate="")
    found = parse_page(page(rows), ISIN, TODAY)
    assert found is not None and (found.coupon_pct, found.coupon_freq) == (0.0, None)


@pytest.mark.parametrize(
    "changes",
    [
        {"Isin_Code": OTHER},
        {"Expiry_Date": ""},
        {"Periodic_Coupon_Rate": ""},
        {"Coupon_Frequency": "At maturity"},
        {"Denomination": "Btp Tf 0,10% Mg33 Eur", "Periodic_Coupon_Rate": ""},
    ],
)
def test_incomplete_or_foreign_pages_give_nothing(changes: dict[str, str]) -> None:
    assert parse_page(page(mot(**changes)), ISIN, TODAY) is None


class FakeSite:
    """Answers each URL with a page, or fails as ``requests`` would."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.asked: list[str] = []

    def __call__(self, url: str) -> requests.Response:
        self.asked.append(url)
        if url not in self.pages:
            raise requests.HTTPError("404")
        response = requests.Response()
        response.status_code = 200
        response.encoding = "utf-8"
        response._content = self.pages[url].encode()
        return response


def test_the_eurotlx_page_is_asked_when_the_first_is_not_the_bond(tmp_path: Path) -> None:
    site = FakeSite(
        {
            MOT_URL.format(isin=ISIN): "<html>no such instrument</html>",
            EUROTLX_URL.format(isin=ISIN): page(mot()),
        }
    )
    assert BorsaItaliana(tmp_path / "bonds.json", 7, get=site)(ISIN) is not None
    assert site.asked == [MOT_URL.format(isin=ISIN), EUROTLX_URL.format(isin=ISIN)]


@pytest.mark.parametrize("error", [requests.ConnectionError, requests.Timeout])
def test_a_site_that_cannot_be_reached_is_asked_only_once(
    error: type[requests.RequestException], tmp_path: Path
) -> None:
    cache = tmp_path / "bonds.json"
    BorsaItaliana(cache, 7, get=FakeSite({MOT_URL.format(isin=OTHER): page(mot(Isin_Code=OTHER))}))(
        OTHER
    )
    asked: list[str] = []

    def down(url: str) -> requests.Response:
        asked.append(url)
        raise error("unreachable")

    listed = BorsaItaliana(cache, 7, get=down)
    assert listed(ISIN) is None
    assert listed(ISIN) is None
    assert asked == [MOT_URL.format(isin=ISIN)]
    assert listed(OTHER) is not None  # what is cached is still used


def test_found_terms_are_cached_until_they_expire(tmp_path: Path) -> None:
    cache, now = tmp_path / "bonds.json", datetime(2026, 1, 1)
    site = FakeSite({MOT_URL.format(isin=ISIN): page(mot())})
    first = BorsaItaliana(cache, 7, get=site, now=lambda: now)(ISIN)
    assert BorsaItaliana(cache, 7, get=FakeSite({}), now=lambda: now)(ISIN) == first
    later = now + timedelta(days=8)
    assert BorsaItaliana(cache, 7, get=FakeSite({}), now=lambda: later)(ISIN) is None


def test_a_bond_that_is_not_found_is_not_remembered(tmp_path: Path) -> None:
    cache = tmp_path / "bonds.json"
    assert BorsaItaliana(cache, 7, get=FakeSite({}))(ISIN) is None
    assert not cache.exists()


def infer(
    terms: ListedBond | None, name: str, listings: dict[str, list[dict[str, object]]] | None = None
) -> tuple[AppConfig, Diagnostics, FakeOpenFigi]:
    fake = FakeOpenFigi(listings=listings or {})
    config, diagnostics = AppConfig(), Diagnostics()
    resolver = IsinResolver(config.sources.openfigi, diagnostics=diagnostics, post=fake.post)
    line = Position(isin=ISIN, name=name, quantity=8000, value=8000, price=100.0)
    portfolio = Portfolio.from_positions([line], extraction_date=datetime(2026, 1, 1))
    done = complete_config(config, portfolio, resolver, diagnostics, listed=lambda _: terms)
    return done, diagnostics, fake


def test_listed_terms_come_before_openfigi() -> None:
    figi = {ISIN: [{"ticker": "BTPS 4.1 10/10/28 VALR", "marketSector": "Govt"}]}
    terms = ListedBond(date(2028, 10, 10), 4.5, 4, accrual_start=date(2023, 10, 10))
    done, diagnostics, _ = infer(terms, "BTP VALORE SC OTT28", figi)
    [bond] = done.bonds
    assert (bond.coupon_pct, bond.coupon_freq, bond.accrual_start) == (4.5, 4, date(2023, 10, 10))
    assert diagnostics.has("bond_rate_may_change")  # OpenFIGI's tag still counts
    assert not diagnostics.has("bond_step_up_approximate")


def test_a_listed_floater_is_included_at_todays_rate() -> None:
    terms = ListedBond(date(2032, 4, 15), 3.955, 2, variable=True)
    done, diagnostics, fake = infer(terms, "BTP CCT AP32")
    assert [b.coupon_pct for b in done.bonds] == [3.955]
    assert diagnostics.has("bond_variable_approximate")
    assert len(fake.calls) == 1  # the ISIN lookup only: no search by name


def test_a_listed_floater_moves_with_rates_for_one_coupon_period_only() -> None:
    terms = ListedBond(date(2032, 4, 15), 3.955, 2, variable=True)
    done, _, _ = infer(terms, "BTP CCT AP32")
    [held] = _reconcile_bonds(done, {ISIN: 8000.0}, TODAY, 0.05)
    assert held.modified_duration == 0.5  # not the five years to a fixed bond's maturity


@pytest.mark.parametrize("enabled", [True, False])
def test_the_site_is_asked_only_when_enabled(
    enabled: bool, examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    install(monkeypatch, FakeOpenFigi(listings={}))
    asked: list[str] = []
    monkeypatch.setattr(BorsaItaliana, "_fetch", lambda self, isin: asked.append(isin))
    config = AppConfig(sources={"borsa_italiana": {"enabled": enabled}})
    infer_configuration(config, examples_dir / "example_portfolio.csv", Diagnostics())
    assert bool(asked) is enabled


def test_openfigi_is_used_when_the_bond_is_not_listed() -> None:
    figi = {ISIN: [{"ticker": "BTPS 3.25 06/13/27", "marketSector": "Govt"}]}
    done, _, _ = infer(None, "BTP GIU27", figi)
    assert [b.coupon_pct for b in done.bonds] == [3.25]
