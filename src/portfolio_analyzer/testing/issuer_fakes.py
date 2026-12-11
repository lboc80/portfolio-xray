"""Fake issuer endpoints: iShares CSV, Xtrackers (DWS) Excel, SPDR (SSGA) Excel.

Each renderer reproduces the file layout the parsers sniff — the preamble
lines, the header synonyms, the number style, the asset-class column with cash
and derivative rows to be filtered out — for a synthetic fund from
:mod:`portfolio_analyzer.testing.holdings_universe`.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from portfolio_analyzer.testing.fakes import FakeHttp, FakeResponse
from portfolio_analyzer.testing.holdings_universe import FUNDS, Company, fund_constituents

__all__ = [
    "ISHARES_HTML_PAGE",
    "IssuerFakes",
    "render_ishares_csv",
    "render_ssga_xlsx",
    "render_xtrackers_xlsx",
    "weights_for",
]

ISHARES_HTML_PAGE = (
    b"<html><head><title>iShares Core Fund | iShares</title></head><body></body></html>"
)

_ITALIAN_COUNTRY = {
    "United States": "Stati Uniti d'America",
    "United Kingdom": "Regno Unito",
    "Germany": "Germania",
    "France": "Francia",
    "Switzerland": "Svizzera",
    "Netherlands": "Paesi Bassi",
    "Denmark": "Danimarca",
    "Italy": "Italia",
    "Spain": "Spagna",
    "Sweden": "Svezia",
    "Ireland": "Irlanda",
    "Japan": "Giappone",
}
_ITALIAN_SECTOR = {
    "Information Technology": "Tecnologia dell'informazione",
    "Financials": "Finanziari",
    "Health Care": "Assistenza sanitaria",
    "Consumer Discretionary": "Beni di consumo voluttuari",
    "Consumer Staples": "Beni di prima necessità",
    "Communication Services": "Servizi di comunicazione",
    "Industrials": "Prodotti industriali",
    "Materials": "Materie prime",
    "Energy": "Energia",
    "Utilities": "Servizi di pubblica utilità",
    "Real Estate": "Immobiliare",
}
_ISO2 = {"Germany": "DE", "France": "FR", "Italy": "IT", "Netherlands": "NL", "Spain": "ES"}


def weights_for(companies: Iterable[Company]) -> list[tuple[Company, float]]:
    """Weights in percent proportional to size, summing to 100 exactly in
    floating point (the last constituent absorbs the rounding)."""
    cs = list(companies)
    total = sum(c.size for c in cs)
    ws = [round(c.size / total * 100.0, 4) for c in cs]
    ws[-1] = round(100.0 - sum(ws[:-1]), 4)
    return list(zip(cs, ws, strict=True))


# ------------------------------------------------------------------ renderers
def render_ishares_csv(fund: str, as_of: str = "27-Jun-2025") -> bytes:
    """The ``Download Holdings`` CSV of the iShares UK site."""
    lines = [
        f'Fund Holdings as of,"{as_of}"',
        'Inception Date,"25-Sep-2009"',
        'Shares Outstanding,"1,000,000.00"',
        'Stock,"-"',
        'Bond,"-"',
        'Cash,"-"',
        'Other,"-"',
        "\xa0",
        "Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Nominal,ISIN,"
        "Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date",
    ]
    for company, w in weights_for(fund_constituents(fund)):
        sector = company.sector or "Other"
        mv = f"{w * 10_000:,.2f}"
        lines.append(
            f'"{_ticker(company)}","{company.name}","{sector}","Equity","{mv}","{w:.2f}",'
            f'"{mv}","100.00","{company.isin}","10.00","{company.country}","XNYS","USD",'
            '"1.00","USD","-"'
        )
    lines.append(
        '"XTSLA","BLK CSH FND TREASURY SL AGENCY","Cash and/or Derivatives","Money Market",'
        '"1,000.00","0.35","1,000.00","1,000.00","US0000000000","1.00","United States",'
        '"-","USD","1.00","USD","-"'
    )
    lines.append(
        '"ESU5","S&P 500 EMINI SEP 25","Cash and/or Derivatives","Futures","0.00","0.00",'
        '"5,000.00","2.00","-","1.00","United States","-","USD","1.00","USD","-"'
    )
    lines.append(
        '"EUR","EUR CASH","Cash and/or Derivatives","Cash","500.00","0.12",'
        '"500.00","500.00","-","1.00","Germany","-","EUR","1.08","EUR","-"'
    )
    lines.append("\xa0")
    lines.append('"The content contained herein is owned or licensed by BlackRock"')
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_xtrackers_xlsx(fund: str, locale: str = "ITA/ITA") -> bytes:
    """The Xtrackers constituent export (Excel); the Italian locale uses Italian
    country/sector names and comma decimals, others use English and points."""
    italian = locale.startswith("ITA")
    rows: list[list[Any]] = [
        ["Xtrackers MSCI Europe UCITS ETF 1C", None, None, None, None, None],
        ["Composizione al", "30/06/2025", None, None, None, None],
        [None] * 6,
    ]
    if italian:
        rows.append(["Nome", "ISIN", "Paese", "Settore", "Tipo di titolo", "Peso"])
    else:
        rows.append(
            ["Name", "ISIN", "Country", "Industry Classification", "Type of Security", "Weighting"]
        )
    for i, (company, w) in enumerate(weights_for(fund_constituents(fund))):
        if italian:
            country = _ITALIAN_COUNTRY.get(company.country, company.country)
            if i % 4 == 3 and company.country in _ISO2:
                country = _ISO2[company.country]  # some rows carry ISO codes
            sector = _ITALIAN_SECTOR.get(company.sector, company.sector)
            weight: Any = f"{w:.2f}".replace(".", ",") + "%"
            kind = "Azioni"
        else:
            country, sector, weight, kind = company.country, company.sector, w, "Equity"
        rows.append([company.name.title(), company.isin, country, sector, kind, weight])
    rows.append(
        [
            "Liquidità" if italian else "Cash",
            "",
            "",
            "",
            "Liquidità" if italian else "Cash",
            "0,40%" if italian else 0.40,
        ]
    )
    return _xlsx_bytes({"Constituents": rows, "Info": [["Fund", "Xtrackers"]]})


def render_ssga_xlsx(fund: str, as_of: str = "27-Jun-2025") -> bytes:
    """The SPDR daily holdings Excel (EMEA)."""
    rows: list[list[Any]] = [
        ["Fund Name:", "SPDR MSCI ETF"],
        ["Ticker Symbol:", fund.upper()],
        [f"Holdings: as of {as_of}"],
        [None],
        [
            "Name",
            "Ticker",
            "Identifier",
            "SEDOL",
            "Weight",
            "Sector Classification",
            "Shares Held",
            "Local Currency",
            "Country",
        ],
    ]
    for company, w in weights_for(fund_constituents(fund)):
        rows.append(
            [
                company.name,
                _ticker(company),
                company.isin,
                "B000000",
                w,
                company.sector or "Unassigned",
                1000,
                "USD",
                company.country,
            ]
        )
    rows.append(["USD CASH", "-", "-", "-", 0.25, "Unassigned", 0, "USD", "United States"])
    return _xlsx_bytes({"holdings": rows})


def _ticker(company: Company) -> str:
    return re.sub(r"[^A-Z]", "", company.name)[:4]


def _xlsx_bytes(sheets: dict[str, list[list[Any]]]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, rows in sheets.items():
            width = max((len(r) for r in rows), default=0)
            padded = [[*r, *([None] * (width - len(r)))] for r in rows]
            pd.DataFrame(padded).to_excel(writer, sheet_name=name, header=False, index=False)
    return buf.getvalue()


# ------------------------------------------------------------------ routes
@dataclass
class IssuerFakes:
    """Register issuer endpoints on a :class:`FakeHttp`.

    ``ishares_html`` lists portfolio ids whose download answers the fund's HTML
    page instead of the CSV (the failure mode of a redesigned site);
    ``ishares_down`` ids answer HTTP 500; ``dws_failing_locales`` lists DWS
    locale prefixes that answer 500 (the adapter tries the next one);
    ``ssga_down`` tickers answer 404.
    """

    ishares_html: set[str] = field(default_factory=set)
    ishares_down: set[str] = field(default_factory=set)
    dws_failing_locales: set[str] = field(default_factory=set)
    ssga_down: set[str] = field(default_factory=set)
    as_of: str = "27-Jun-2025"

    def register(self, http: FakeHttp) -> None:
        http.add(lambda url: "get-fund-document?" in url, self._ishares_new)
        http.add(lambda url: "1506575576011.ajax" in url, self._ishares_old)
        http.add("https://etf.dws.com/etfdata/export/", self._dws)
        http.add("https://www.ssga.com/library-content/products/fund-data/etfs/emea/", self._ssga)

    # --- iShares
    def _ishares_new(self, url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        m = re.search(r"portfolioId=(\d+)", url)
        return self._ishares(m.group(1) if m else "", url)

    def _ishares_old(self, url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        m = re.search(r"/products/(\d+)/", url)
        # The old endpoint of the redesigned site always answers the HTML page.
        del m
        return FakeResponse(
            content=ISHARES_HTML_PAGE, headers={"Content-Type": "text/html"}, url=url
        )

    def _ishares(self, pid: str, url: str) -> FakeResponse:
        if pid in self.ishares_down or pid not in FUNDS:
            return FakeResponse(status_code=500, content=b"error", url=url)
        if pid in self.ishares_html:
            return FakeResponse(
                content=ISHARES_HTML_PAGE, headers={"Content-Type": "text/html"}, url=url
            )
        body = render_ishares_csv(FUNDS[pid], self.as_of)
        return FakeResponse(content=body, headers={"Content-Type": "text/csv"}, url=url)

    # --- Xtrackers
    def _dws(self, url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        m = re.search(r"/export/([A-Z]{3}/[A-Z]{3})/excel/product/constituent/([A-Z0-9]{12})/", url)
        if not m:
            return FakeResponse(status_code=404, content=b"not found", url=url)
        locale, isin = m.group(1), m.group(2)
        if locale in self.dws_failing_locales or isin not in FUNDS:
            return FakeResponse(status_code=500, content=b"error", url=url)
        return FakeResponse(content=render_xtrackers_xlsx(FUNDS[isin], locale), url=url)

    # --- SSGA
    def _ssga(self, url: str, params: dict[str, Any]) -> FakeResponse:
        del params
        m = re.search(r"holdings-daily-emea-en-([a-z0-9-]+)\.xlsx", url)
        ticker = m.group(1) if m else ""
        if ticker in self.ssga_down or ticker not in FUNDS:
            return FakeResponse(status_code=404, content=b"not found", url=url)
        return FakeResponse(content=render_ssga_xlsx(FUNDS[ticker], self.as_of), url=url)
