"""Importer for any CSV export, driven by a column mapping from the YAML.

The mapping (``portfolio.generic_csv``) names the separator, the decimal and
thousands marks, the encoding, an optional date format and, for each
canonical field, the column header. Lines before the header row may declare
the portfolio total and the extraction date as ``Prefix : value``.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path

from portfolio_analyzer.config.models import GenericCsvMapping
from portfolio_analyzer.importers.base import ExportParseError
from portfolio_analyzer.portfolio.schema import Portfolio, Position

__all__ = ["GenericCsvImporter", "parse_number"]


def parse_number(text: str, decimal: str = ".", thousands: str | None = None) -> float:
    s = text.strip()
    if not s:
        return 0.0
    if thousands:
        s = s.replace(thousands, "")
    if decimal != ".":
        s = s.replace(decimal, ".")
    s = s.replace("%", "").replace("€", "").replace("EUR", "").strip()
    try:
        return float(s)
    except ValueError as e:
        raise ExportParseError(f"cannot parse number {text!r}") from e


class GenericCsvImporter:
    name = "generic_csv"

    def __init__(self, mapping: GenericCsvMapping) -> None:
        self.mapping = mapping

    def sniff(self, text: str) -> bool:
        required = {self.mapping.columns[k] for k in ("isin", "quantity", "value")}
        for line in text.splitlines()[:50]:
            cells = {c.strip() for c in line.split(self.mapping.separator)}
            if required <= cells:
                return True
        return False

    def load(self, path: str | Path) -> Portfolio:
        return self.parse(Path(path).read_text(encoding=self.mapping.encoding))

    def parse(self, text: str) -> Portfolio:
        m = self.mapping
        rows = list(csv.reader(io.StringIO(text), delimiter=m.separator))
        header_idx = self._find_header(rows)
        header = [c.strip() for c in rows[header_idx]]
        col = {name: idx for idx, name in enumerate(header)}
        field_col: dict[str, int] = {f: col[h] for f, h in m.columns.items() if h in col}
        for field in ("isin", "quantity", "value"):
            if field not in field_col:
                raise ExportParseError(f"column {m.columns[field]!r} ({field}) not found")

        total = self._header_number(rows[:header_idx], m.total_value_field)
        extraction = self._header_date(rows[:header_idx], m.extraction_date_field)

        positions: list[Position] = []
        for r in rows[header_idx + 1 :]:
            if not r or len(r) < len(header) or not r[field_col["isin"]].strip():
                continue
            positions.append(
                Position(
                    isin=r[field_col["isin"]].strip().upper(),
                    name=self._cell(r, field_col, "name") or r[field_col["isin"]].strip(),
                    quantity=self._number(r, field_col, "quantity") or 0.0,
                    value=self._number(r, field_col, "value") or 0.0,
                    price=self._number(r, field_col, "price") or None,
                    average_cost=self._number(r, field_col, "average_cost") or None,
                    currency=self._cell(r, field_col, "currency") or "EUR",
                    symbol=self._cell(r, field_col, "symbol") or None,
                )
            )
        return Portfolio.from_positions(
            positions, total_value=total, extraction_date=extraction, source=self.name
        )

    # ----------------------------------------------------------------- helpers
    def _find_header(self, rows: list[list[str]]) -> int:
        wanted = {self.mapping.columns[k] for k in ("isin", "quantity", "value")}
        for i, r in enumerate(rows):
            if wanted <= {c.strip() for c in r}:
                return i
        raise ExportParseError(f"header row with columns {sorted(wanted)} not found")

    @staticmethod
    def _cell(row: list[str], field_col: dict[str, int], field: str) -> str | None:
        idx = field_col.get(field)
        if idx is None or idx >= len(row):
            return None
        return row[idx].strip() or None

    def _number(self, row: list[str], field_col: dict[str, int], field: str) -> float | None:
        text = self._cell(row, field_col, field)
        if text is None:
            return None
        return parse_number(text, self.mapping.decimal, self.mapping.thousands)

    def _header_number(self, rows: list[list[str]], prefix: str | None) -> float | None:
        if not prefix:
            return None
        for r in rows:
            if r and r[0].strip().startswith(prefix):
                value = r[0].split(":", 1)[1] if ":" in r[0] else (r[1] if len(r) > 1 else "")
                return parse_number(value, self.mapping.decimal, self.mapping.thousands)
        return None

    def _header_date(self, rows: list[list[str]], prefix: str | None) -> datetime | None:
        if not prefix:
            return None
        for r in rows:
            if r and r[0].strip().startswith(prefix):
                value = (
                    r[0].split(":", 1)[1] if ":" in r[0] else (r[1] if len(r) > 1 else "")
                ).strip()
                if self.mapping.date_format:
                    try:
                        return datetime.strptime(value, self.mapping.date_format)
                    except ValueError:
                        return None
                try:
                    return datetime.fromisoformat(value)
                except ValueError:
                    return None
        return None
