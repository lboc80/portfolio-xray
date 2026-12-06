"""Importer for the Directa SIM ``P_TOTALE`` portfolio export.

Layout: a few ``Key : value`` header lines (portfolio name, account,
extraction date, declared total), then a ``;``-separated table whose first
column is ``Strumento``. Numbers use the Italian style (``1.234,56``); bond
prices are per 100 nominal. Lines after the table with an empty first cell
(totals) are ignored, exactly as the legacy parser did.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path

from portfolio_analyzer.importers.base import ExportParseError
from portfolio_analyzer.portfolio.schema import Portfolio, Position

__all__ = ["DirectaImporter", "parse_it_number"]

HEADER_FIRST_COLUMN = "Strumento"
COL_ISIN = "Isin"
COL_QUANTITY = "Quantita"
COL_AVG_COST = "Prezzo medio"
COL_VALUE = "Valore attuale"
COL_PRICE = "Prezzo"
COL_TICKER = "Ticker"
COL_CURRENCY = "Divisa"
TOTAL_PREFIX = "Valore portafoglio"
DATE_PREFIX = "Data estrazione"
DATE_FORMATS = ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y")


def parse_it_number(text: str) -> float:
    """``'1.234,56'`` → ``1234.56``; empty → ``0.0`` (legacy ``_num_it``)."""
    s = text.strip().replace(".", "").replace(",", ".")
    return float(s) if s else 0.0


def _header_value(rows: list[list[str]], prefix: str) -> str | None:
    for r in rows:
        if r and r[0].startswith(prefix):
            return r[0].split(":", 1)[1].strip()
    return None


def _parse_date(text: str | None) -> datetime | None:
    if not text:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


class DirectaImporter:
    name = "directa"

    def sniff(self, text: str) -> bool:
        head = text[:2000]
        return f"{HEADER_FIRST_COLUMN};" in head and f";{COL_ISIN};" in head

    def load(self, path: str | Path) -> Portfolio:
        return self.parse(Path(path).read_text(encoding="utf-8-sig"))

    def parse(self, text: str) -> Portfolio:
        rows = list(csv.reader(io.StringIO(text), delimiter=";"))
        try:
            header_idx = next(i for i, r in enumerate(rows) if r and r[0] == HEADER_FIRST_COLUMN)
        except StopIteration:
            raise ExportParseError(
                f"no '{HEADER_FIRST_COLUMN}' header row: not a Directa export"
            ) from None
        header = rows[header_idx]
        col = {name: idx for idx, name in enumerate(header)}
        for required in (COL_ISIN, COL_QUANTITY, COL_VALUE):
            if required not in col:
                raise ExportParseError(f"column '{required}' missing from the Directa export")

        total_text = _header_value(rows, TOTAL_PREFIX)
        total = None
        if total_text:
            total = parse_it_number(total_text.replace("€", "").replace("EUR", ""))
        extraction = _parse_date(_header_value(rows, DATE_PREFIX))

        positions: list[Position] = []
        for r in rows[header_idx + 1 :]:
            if not r or not r[0].strip() or len(r) < len(header):
                continue
            price = parse_it_number(r[col[COL_PRICE]]) if COL_PRICE in col else 0.0
            avg = parse_it_number(r[col[COL_AVG_COST]]) if COL_AVG_COST in col else 0.0
            currency = r[col[COL_CURRENCY]].strip() if COL_CURRENCY in col else ""
            symbol = r[col[COL_TICKER]].strip() if COL_TICKER in col else ""
            positions.append(
                Position(
                    isin=r[col[COL_ISIN]].strip(),
                    name=r[0].strip(),
                    quantity=parse_it_number(r[col[COL_QUANTITY]]),
                    value=parse_it_number(r[col[COL_VALUE]]),
                    price=price or None,
                    average_cost=avg or None,
                    currency=currency or "EUR",
                    symbol=symbol or None,
                )
            )
        return Portfolio.from_positions(
            positions, total_value=total or None, extraction_date=extraction, source=self.name
        )
