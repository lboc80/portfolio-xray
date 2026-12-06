"""Reading and normalising issuer holdings files (legacy ``_COL_*``,
``_trova_colonna``, ``_num_flessibile``, ``_leggi_file_holdings``,
``_parse_tabella_holdings``).

The multilingual column synonyms stay in code: they describe issuer files,
not the user's portfolio.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Final, cast

import numpy as np
import pandas as pd

from portfolio_analyzer.lookthrough.base import HOLDING_COLUMNS, HoldingsTable
from portfolio_analyzer.lookthrough.normalize import canonical_country, canonical_sector

__all__ = [
    "COLUMN_SYNONYMS",
    "find_column",
    "parse_holdings_table",
    "parse_number",
    "read_raw_table",
]

COLUMN_SYNONYMS: Final[dict[str, tuple[str, ...]]] = {
    "name": (
        "name", "nome", "titolo", "holding", "security name", "security",
        "constituent", "company", "issuer", "emittente", "azienda",
        "descrizione", "bezeichnung", "wertpapier",
    ),
    "weight": (
        "weight (%)", "weight", "weighting", "peso", "% of market value",
        "% of net assets", "% net assets", "% of fund", "% del patrimonio",
        "% delle attivit", "% del valore", "% valore di mercato",
        "percent", "allocation", "gewichtung", "anteil", "% of assets",
    ),
    "country": (
        "location", "country", "paese", "nazione", "nazionalit",
        "country of risk", "land", "domicil", "sede",
    ),
    "sector": (
        "sector", "settore", "industry classification", "industry",
        "gics", "icb", "branche", "sektor",
    ),
    "isin": ("isin",),
    "asset_class": (
        "asset class", "classe", "type of security", "security type",
        "tipo di titolo", "tipologia", "anlageklasse", "asset type",
    ),
}  # fmt: skip

_EQUITY_CLASS = r"equit|azion|stock|share|aktie|common"
_HEADER_SCAN_ROWS = 60


def parse_number(value: object) -> float:
    """``'4,95'``, ``'4.95'``, ``'1,234.5'``, ``'4.95%'``, ``0.0495`` → float;
    anything unreadable → NaN."""
    if value is None:
        return float("nan")
    if isinstance(value, int | float | np.number):
        return float(value)
    text = str(value).strip().replace("%", "").replace(" ", "").replace("\u00a0", "")
    if text in ("", "-", "--"):
        return float("nan")
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def find_column(
    headers: list[str], synonyms: tuple[str, ...], exclude: tuple[str, ...] = ()
) -> int | None:
    """Index of the first header equal to, starting with or containing one of
    ``synonyms`` (case-insensitive), skipping headers containing an
    ``exclude`` word; ``None`` when absent."""
    for i, header in enumerate(headers):
        low = str(header).strip().lower()
        if any(e in low for e in exclude):
            continue
        if any(low == s or low.startswith(s) or s in low for s in synonyms):
            return i
    return None


def read_raw_table(source: bytes | str | Path, filename: str) -> pd.DataFrame:
    """An xlsx/xls/csv file (any separator) as a header-less frame; for a
    workbook the sheet with the most rows (the holdings)."""
    low = filename.lower()
    if low.endswith((".xlsx", ".xlsm", ".xls")):
        stream = io.BytesIO(source) if isinstance(source, bytes) else source
        sheets = pd.read_excel(stream, header=None, sheet_name=None)
        return max(sheets.values(), key=len)
    if isinstance(source, bytes):
        text = source.decode("utf-8-sig", errors="replace")
    else:
        text = Path(source).read_text(encoding="utf-8-sig", errors="replace")
    head = "\n".join(text.splitlines()[:40])
    sep = ";" if head.count(";") > head.count(",") else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=sep))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows])


def _text_cells(row: pd.Series) -> list[str]:
    return ["" if isinstance(x, float) and np.isnan(x) else str(x) for x in row.tolist()]


def parse_holdings_table(raw: pd.DataFrame) -> HoldingsTable:
    """Locate the header row of a header-less frame and return the equity
    holdings as a :class:`HoldingsTable` (weights in percent summing to 100).

    Only equity rows survive when the file has an asset-class column that
    identifies some; weights given as fractions (total ≤ 1.5) are converted
    to percent; countries and sectors are canonicalised. Raises
    :class:`ValueError` when no header with a name and a weight column is
    found in the first 60 rows, or when no row has a positive weight.
    """
    raw = raw.dropna(how="all").reset_index(drop=True)
    header_row: int | None = None
    cols: dict[str, int | None] = {}
    for i in range(min(len(raw), _HEADER_SCAN_ROWS)):
        headers = _text_cells(raw.iloc[i])
        c_name = find_column(headers, COLUMN_SYNONYMS["name"], exclude=("ticker",))
        c_weight = find_column(headers, COLUMN_SYNONYMS["weight"], exclude=("notional",))
        if c_name is not None and c_weight is not None and c_name != c_weight:
            header_row = i
            cols = {
                "name": c_name,
                "weight": c_weight,
                "country": find_column(headers, COLUMN_SYNONYMS["country"]),
                "sector": find_column(headers, COLUMN_SYNONYMS["sector"]),
                "isin": find_column(headers, COLUMN_SYNONYMS["isin"]),
                "asset_class": find_column(headers, COLUMN_SYNONYMS["asset_class"]),
            }
            break
    if header_row is None:
        raise ValueError("header (name + weight) not found in the file")

    body = raw.iloc[header_row + 1 :]

    def column(index: int) -> pd.Series:
        return body[body.columns[index]]

    out = pd.DataFrame(
        {
            "name": column(cast(int, cols["name"])).astype(str).str.strip(),
            "weight": column(cast(int, cols["weight"])).map(parse_number),
        }
    )
    for key in ("country", "sector", "isin", "asset_class"):
        index = cols[key]
        out[key] = column(index).astype(str).str.strip() if index is not None else ""
    out = out[out["weight"].notna() & (out["name"] != "") & (out["name"].str.lower() != "nan")]
    if cols["asset_class"] is not None:
        equity = out["asset_class"].str.lower().str.contains(_EQUITY_CLASS, regex=True)
        if equity.any():
            out = out[equity]
    out = out[out["weight"] > 0]
    if out.empty:
        raise ValueError("no equity row with positive weight")
    total = out["weight"].sum()
    if total <= 1.5:  # weights given as fractions
        out["weight"] = out["weight"] * 100.0
        total = out["weight"].sum()
    out["weight"] = out["weight"] / total * 100.0
    out["country"] = out["country"].map(canonical_country)
    out["sector"] = out["sector"].replace({"nan": "", "None": ""}).map(canonical_sector)
    return HoldingsTable(out[list(HOLDING_COLUMNS)].reset_index(drop=True))
