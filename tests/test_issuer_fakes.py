from __future__ import annotations

import importlib.util
import re
from datetime import date, datetime
from pathlib import Path
from types import ModuleType

import pytest

from portfolio_analyzer.testing.clock import freeze_clock, no_sleep
from portfolio_analyzer.testing.fakes import FakeHttp
from portfolio_analyzer.testing.holdings_universe import FUNDS, fund_constituents
from portfolio_analyzer.testing.issuer_fakes import (
    IssuerFakes,
    render_ishares_csv,
    render_ssga_xlsx,
    render_xtrackers_xlsx,
    weights_for,
)


@pytest.fixture(scope="module")
def legacy(repo_root: Path) -> ModuleType:
    """The scrubbed legacy script, imported once (its parsers are the oracle)."""
    path = repo_root / "legacy" / "portfolio_full_suite_analysis.py"
    if not path.exists():
        pytest.skip("legacy/ is local only, not in the repo")
    spec = importlib.util.spec_from_file_location("legacy_suite", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_weights_sum_to_100() -> None:
    for fund in set(FUNDS.values()):
        ws = weights_for(fund_constituents(fund))
        assert sum(w for _, w in ws) == pytest.approx(100.0, abs=1e-9)
        assert all(w > 0 for _, w in ws)


def test_fund_memberships_overlap_as_designed() -> None:
    world = {c.name for c in fund_constituents("world")}
    sp500 = {c.name for c in fund_constituents("sp500")}
    em = {c.name for c in fund_constituents("em")}
    small = {c.name for c in fund_constituents("smallcap")}
    assert sp500 < world
    assert not (em & world)
    assert not (small & world)
    assert {c.name for c in fund_constituents("it_sector")} < sp500
    assert {c.name for c in fund_constituents("quality")} < world


def test_ishares_csv_parses_with_the_legacy_parser(legacy: ModuleType) -> None:
    raw = render_ishares_csv("world")
    df = legacy._parse_tabella_holdings(legacy._leggi_file_holdings(raw, "h.csv"))
    assert legacy._ishares_data(raw.decode()) == "27-Jun-2025"
    assert df["peso"].sum() == pytest.approx(100.0)
    assert len(df) == len(fund_constituents("world"))  # cash and futures filtered out
    assert set(df.columns) == {"nome", "isin", "paese", "settore", "peso"}
    assert "APPLE INC" in set(df["nome"])
    assert (df["paese"] == "Stati Uniti").sum() > 0  # legacy normalises to Italian


def test_xtrackers_xlsx_parses_in_both_locales(legacy: ModuleType) -> None:
    for locale in ("ITA/ITA", "GBR/ENG"):
        raw = render_xtrackers_xlsx("europe", locale)
        df = legacy._parse_tabella_holdings(legacy._leggi_file_holdings(raw, "h.xlsx"))
        assert df["peso"].sum() == pytest.approx(100.0)
        assert len(df) == len(fund_constituents("europe"))
        assert "Germania" in set(df["paese"])  # long Italian names and ISO codes both map
        assert "Tecnologia" in set(df["settore"])


def test_ssga_xlsx_parses_with_the_legacy_parser(legacy: ModuleType) -> None:
    raw = render_ssga_xlsx("em")
    df = legacy._parse_tabella_holdings(legacy._leggi_file_holdings(raw, "h.xlsx"))
    assert df["peso"].sum() == pytest.approx(100.0)
    # no asset-class column in the SPDR file: the cash row survives (legacy behaviour)
    assert len(df) == len(fund_constituents("em")) + 1
    assert "Cina" in set(df["paese"])


def test_issuer_routes_and_failure_modes() -> None:
    http = FakeHttp()
    IssuerFakes(
        ishares_html={"280510"},
        ishares_down={"270048"},
        dws_failing_locales={"ITA/ITA"},
        ssga_down={"spym-gy"},
    ).register(http)
    base = "https://www.ishares.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?"
    ok = http.get(base + "appType=PRODUCT_PAGE&portfolioId=251882&component=holdings")
    assert ok.status_code == 200 and ok.content.startswith(b"Fund Holdings as of")
    html = http.get(base + "portfolioId=280510")
    assert b"<html" in html.content[:20]
    assert http.get(base + "portfolioId=270048").status_code == 500
    old = http.get(
        "https://www.ishares.com/uk/individual/en/products/251882/x/1506575576011.ajax?fileType=csv"
    )
    assert b"<html" in old.content[:20]
    dws = "https://etf.dws.com/etfdata/export/{}/excel/product/constituent/LU0274209237/"
    assert http.get(dws.format("ITA/ITA")).status_code == 500
    r = http.get(dws.format("GBR/ENG"))
    assert r.status_code == 200 and r.content[:2] == b"PK"
    assert (
        http.get(dws.format("GBR/ENG").replace("LU0274209237", "LU0000000000")).status_code == 500
    )
    ssga = "https://www.ssga.com/library-content/products/fund-data/etfs/emea/holdings-daily-emea-en-{}.xlsx"
    assert http.get(ssga.format("spym-gy")).status_code == 404
    assert http.get(ssga.format("spy5-gy")).content[:2] == b"PK"


def test_freeze_clock_on_the_legacy_module(legacy: ModuleType) -> None:
    as_of = date(2025, 6, 30)
    with freeze_clock(legacy, as_of):
        assert legacy.date.today() == as_of
        assert legacy.datetime.now().strftime("%d/%m/%Y") == "30/06/2025"
        assert isinstance(legacy.date.today(), date)
        assert (legacy.date(2027, 6, 13) - legacy.date.today()).days == 713
        bond = {
            "isin": "X",
            "nome": "ZC",
            "tipo": "BOT",
            "nominale": 1000.0,
            "scadenza": legacy.date(2026, 6, 30),
            "cedola_pct": 0.0,
            "valore_attuale": 970.0,
        }
        y1 = legacy.calcola_rendimento_annuo(bond)
    with freeze_clock(legacy, date(2025, 12, 31)):
        y2 = legacy.calcola_rendimento_annuo(bond)
    assert y1 == pytest.approx((1000 / 970) ** (365.25 / 365) - 1, rel=1e-3)
    assert y2 > y1
    assert legacy.date is date and legacy.datetime is datetime


def test_no_sleep() -> None:
    import time

    with no_sleep():
        start = time.perf_counter()
        time.sleep(5)
        assert time.perf_counter() - start < 0.5


def test_ishares_csv_carries_cash_and_derivative_rows(legacy: ModuleType) -> None:
    raw = render_ishares_csv("sp500")
    grid = legacy._leggi_file_holdings(raw, "h.csv")
    assert re.search(rb'"Cash and/or Derivatives"', raw)
    assert (grid.iloc[:, 2] == "Cash and/or Derivatives").sum() == 3
