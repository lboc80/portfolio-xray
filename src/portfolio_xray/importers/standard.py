"""The portfolio-xray input format, as CSV, JSON or YAML.

The three files carry the same document:

* an optional **label** (the name of the portfolio, shown in the report);
* the **extraction time**, ISO 8601 in UTC (``2026-12-21T10:30:00Z``);
* the **positions**, one per instrument, with the fields of :data:`FIELDS`;
* the **cash**, if any.

CSV layout, ``;``-separated, numbers with a dot as decimal mark and no
thousands separator::

    portfolio nr 3                      <- optional label
    2026-12-21T10:30:00Z                <- extraction time
    instrument;ticker;isin;price;...    <- header (columns matched by name)
    ...                                 <- one row per position
    CASH;;;;;;;2603.10;;;;;;;EUR        <- cash: instrument CASH, no ISIN

The columns of :data:`REQUIRED_COLUMNS` must be in the header, the others may
be left out. A position needs an ISIN, a quantity above zero and an average
cost; an empty ``price`` or ``market_value`` means "value it from the market
prices" (see ``_value_from_market`` in the pipeline). JSON and YAML use the
same names, with ``label``, ``extracted_at``, ``cash`` and ``positions`` at
the top.
"""

from __future__ import annotations

import csv
import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from portfolio_xray.importers.base import ExportParseError
from portfolio_xray.portfolio.schema import Portfolio, Position

__all__ = [
    "FIELDS",
    "OPTIONAL_COLUMNS",
    "REQUIRED_COLUMNS",
    "InputDocument",
    "InputPosition",
    "StandardImporter",
    "detect_format",
    "parse_document",
]

FIELDS: tuple[str, ...] = (
    "instrument",
    "ticker",
    "isin",
    "price",
    "change_pct",
    "quantity",
    "load_value",
    "market_value",
    "unrealized_pl",
    "unrealized_pl_pct",
    "daily_pl",
    "avg_cost",
    "bid",
    "ask",
    "currency",
)
"""Every column of the CSV, in the order the files are written."""

OPTIONAL_COLUMNS: frozenset[str] = frozenset(
    {"ticker", "change_pct", "unrealized_pl", "unrealized_pl_pct", "daily_pl", "bid", "ask"}
)
REQUIRED_COLUMNS: tuple[str, ...] = tuple(f for f in FIELDS if f not in OPTIONAL_COLUMNS)

CASH_INSTRUMENT = "CASH"
"""``instrument`` of the CSV row that declares the cash."""

Format = Literal["csv", "json", "yaml"]
SUFFIXES: dict[str, Format] = {
    ".csv": "csv",
    ".txt": "csv",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class InputPosition(_Model):
    """One position, as the file gives it."""

    instrument: str = ""
    """Name of the instrument; the ISIN stands in for it when empty."""
    ticker: str | None = None
    isin: str = Field(pattern=r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
    price: float | None = Field(default=None, ge=0)
    """Last price (per unit; per 100 nominal for a bond)."""
    change_pct: float | None = None
    quantity: float = Field(gt=0)
    load_value: float | None = Field(default=None, ge=0)
    """What the position cost (quantity times average cost, divided by 100 for a bond)."""
    market_value: float | None = Field(default=None, ge=0)
    unrealized_pl: float | None = None
    unrealized_pl_pct: float | None = None
    daily_pl: float | None = None
    avg_cost: float = Field(gt=0)
    """Average purchase price, same convention as ``price``."""
    bid: float | None = Field(default=None, ge=0)
    ask: float | None = Field(default=None, ge=0)
    currency: str = Field(default="EUR", pattern=r"^[A-Z]{3}$")

    @field_validator("isin", "currency", mode="before")
    @classmethod
    def _upper(cls, value: Any) -> Any:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("ticker", mode="before")
    @classmethod
    def _empty_ticker(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator(
        "price",
        "change_pct",
        "quantity",
        "load_value",
        "market_value",
        "unrealized_pl",
        "unrealized_pl_pct",
        "daily_pl",
        "avg_cost",
        "bid",
        "ask",
    )
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    def to_position(self) -> Position:
        return Position(
            isin=self.isin,
            name=self.instrument or self.isin,
            quantity=self.quantity,
            value=self.market_value or 0.0,
            price=self.price or None,
            average_cost=self.avg_cost,
            currency=self.currency,
            symbol=self.ticker,
        )


class InputDocument(_Model):
    """A whole input file."""

    label: str | None = None
    extracted_at: datetime
    """Extraction time, kept as a naive datetime in UTC."""
    cash: float = 0.0
    positions: list[InputPosition] = Field(min_length=1)

    @field_validator("label", mode="before")
    @classmethod
    def _empty_label(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("extracted_at", mode="after")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            value = value.astimezone(UTC).replace(tzinfo=None)
        return value

    @field_validator("cash")
    @classmethod
    def _finite_cash(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    def to_portfolio(self, source: str = "standard") -> Portfolio:
        isins = [p.isin for p in self.positions]
        duplicates = sorted({i for i in isins if isins.count(i) > 1})
        if duplicates:
            raise ExportParseError(f"the same ISIN appears more than once: {', '.join(duplicates)}")
        positions = [p.to_position() for p in self.positions]
        return Portfolio(
            positions=tuple(positions),
            total_value=sum(p.value for p in positions) + self.cash,
            cash=self.cash,
            extraction_date=self.extracted_at,
            label=self.label,
            source=source,
        )

    # ------------------------------------------------------------------ writing
    def to_csv(self) -> str:
        """The document in the CSV layout (all the columns, empty cells for ``None``)."""
        out = io.StringIO()
        writer = csv.writer(out, delimiter=";", lineterminator="\n")
        if self.label:
            writer.writerow([self.label])
        out.write(_iso(self.extracted_at) + "\n")
        writer.writerow(FIELDS)
        for p in self.positions:
            writer.writerow([_cell(getattr(p, name)) for name in FIELDS])
        if self.cash:
            row = dict.fromkeys(FIELDS, "")
            row.update(instrument=CASH_INSTRUMENT, market_value=_cell(self.cash), currency="EUR")
            writer.writerow(row.values())
        return out.getvalue()

    def to_data(self) -> dict[str, Any]:
        """The document as JSON/YAML data (empty fields left out)."""
        data: dict[str, Any] = {}
        if self.label:
            data["label"] = self.label
        data["extracted_at"] = _iso(self.extracted_at)
        if self.cash:
            data["cash"] = self.cash
        data["positions"] = [
            {k: _plain(v) for k, v in p.model_dump(exclude_none=True).items()}
            for p in self.positions
        ]
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_data(), indent=2, ensure_ascii=False) + "\n"

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_data(), sort_keys=False, allow_unicode=True)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _plain(value: Any) -> Any:
    """Whole floats as integers, so that a quantity of 520 is not written ``520.0``."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(int(value)) if value.is_integer() else repr(value)
    return str(value)


# ---------------------------------------------------------------------- reading
def detect_format(text: str, filename: str | None = None) -> Format:
    """The format from the file extension, or from the content when it says nothing."""
    if filename:
        known = SUFFIXES.get(Path(filename).suffix.lower())
        if known:
            return known
    head = text.lstrip()
    if head.startswith(("{", "[")):
        return "json"
    if any(line.startswith(("positions:", "extracted_at:")) for line in head.splitlines()[:50]):
        return "yaml"
    return "csv"


def parse_document(text: str, fmt: Format) -> InputDocument:
    """The document in ``text``; :class:`ExportParseError` says what is wrong and where."""
    if fmt == "csv":
        data, rows = _csv_data(text)
    else:
        data, rows = _structured_data(text, fmt), None
    try:
        return InputDocument.model_validate(data)
    except ValidationError as e:
        raise ExportParseError(_explain(e, rows)) from None


def _structured_data(text: str, fmt: Format) -> dict[str, Any]:
    try:
        data = json.loads(text) if fmt == "json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        raise ExportParseError(f"not valid {fmt.upper()}: {e}") from None
    if not isinstance(data, dict):
        raise ExportParseError(
            f"the {fmt.upper()} file must hold an object with extracted_at and positions"
        )
    return data


def _csv_data(text: str) -> tuple[dict[str, Any], list[int]]:
    """The CSV as document data, plus the line number of each position."""
    lines = [(n, line) for n, line in enumerate(text.splitlines(), start=1) if _filled(line)]
    if not lines:
        raise ExportParseError("the file is empty")
    data: dict[str, Any] = {}
    if _timestamp(lines[0][1]) is None:
        data["label"] = _cells(lines[0][1])[0].strip()
        lines = lines[1:]
    if not lines or _timestamp(lines[0][1]) is None:
        where = f"line {lines[0][0]}" if lines else "the file"
        raise ExportParseError(
            f"{where}: expected the extraction time in UTC, e.g. 2026-12-21T10:30:00Z"
        )
    data["extracted_at"] = _timestamp(lines[0][1])
    if len(lines) < 2:
        raise ExportParseError("the header line is missing")

    header_line, header_text = lines[1]
    header = [c.strip().lower() for c in _cells(header_text)]
    while header and not header[-1]:
        header.pop()
    unknown = [c for c in header if c not in FIELDS]
    if unknown:
        raise ExportParseError(
            f"line {header_line}: unknown columns {', '.join(map(repr, unknown))}"
            f" (the columns are: {';'.join(FIELDS)})"
        )
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise ExportParseError(f"line {header_line}: missing columns {', '.join(missing)}")
    if len(set(header)) != len(header):
        raise ExportParseError(f"line {header_line}: a column appears twice")

    positions: list[dict[str, Any]] = []
    numbers: list[int] = []
    cash = 0.0
    for number, line in lines[2:]:
        cells = _cells(line)
        if any(c.strip() for c in cells[len(header) :]):
            raise ExportParseError(f"line {number}: more cells than columns")
        row = {name: (cells[i].strip() if i < len(cells) else "") for i, name in enumerate(header)}
        if row["instrument"].upper() == CASH_INSTRUMENT and not row["isin"]:
            cash += _number(row["market_value"], number, "market_value") or 0.0
            continue
        position: dict[str, Any] = {}
        for name, cell in row.items():
            if name in {"instrument", "ticker", "isin", "currency"}:
                if cell or name != "currency":
                    position[name] = cell
            elif cell:
                position[name] = _number(cell, number, name)
        positions.append(position)
        numbers.append(number)
    data["cash"] = cash
    data["positions"] = positions
    return data, numbers


def _filled(line: str) -> bool:
    return bool(line.replace(";", "").strip())


def _cells(line: str) -> list[str]:
    return next(csv.reader([line], delimiter=";"))


def _timestamp(line: str) -> datetime | None:
    """The date and time on ``line``, if that is what it holds (a time of day is required)."""
    text = _cells(line)[0].strip()
    if not text[:1].isdigit() or ":" not in text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _number(cell: str, line: int, column: str) -> float:
    try:
        return float(cell)
    except ValueError:
        hint = " (use a dot for the decimals, no thousands separator)" if "," in cell else ""
        raise ExportParseError(f"line {line}, {column}: {cell!r} is not a number{hint}") from None


def _explain(error: ValidationError, rows: list[int] | None) -> str:
    """Pydantic's errors as ``where: what`` lines, with CSV line numbers when known."""
    lines = []
    for e in error.errors():
        loc = list(e["loc"])
        where = ".".join(str(part) for part in loc) or "file"
        if loc[:1] == ["positions"] and len(loc) >= 2 and isinstance(loc[1], int):
            index = loc[1]
            field = ".".join(str(part) for part in loc[2:])
            if rows is not None:
                where = f"line {rows[index]}"
            else:
                where = f"position {index + 1}"
            where += f", {field}" if field else ""
        message = e["msg"]
        if e["type"] == "missing":
            message = "is required"
        elif e["type"] == "string_pattern_mismatch" and loc[-1:] == ["isin"]:
            message = "is not a valid ISIN"
        lines.append(f"{where}: {message}")
    return "; ".join(lines)


class StandardImporter:
    """Reads the portfolio-xray input format (CSV, JSON or YAML)."""

    name = "standard"

    def sniff(self, text: str) -> bool:
        try:
            parse_document(text, detect_format(text))
        except ExportParseError:
            return False
        return True

    def parse(self, text: str, filename: str | None = None) -> Portfolio:
        return parse_document(text, detect_format(text, filename)).to_portfolio(self.name)

    def load(self, path: str | Path) -> Portfolio:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as e:
            raise ExportParseError(f"{p}: the file is not UTF-8 text: {e}") from None
        return self.parse(text, p.name)


def load_portfolio(path: str | Path) -> Portfolio:
    """Read a portfolio file (positions still unclassified)."""
    return StandardImporter().load(path)
