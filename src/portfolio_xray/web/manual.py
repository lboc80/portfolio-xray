"""Positions typed into the web page, turned into the CSV the pipeline reads.

The page posts one ISIN, name, quantity and average cost (PMC) per row. The
value of a position is not asked: the analysis takes it from the market prices
(see ``_value_from_market`` in the pipeline). ``check`` validates the rows and
``to_csv`` writes them with the headers of ``MAPPING``, so that the generic CSV
importer reads them exactly as it reads an uploaded file.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass

from portfolio_xray.config.models import GenericCsvMapping

__all__ = ["MAPPING", "MAX_ROWS", "Row", "RowError", "check", "to_csv"]

MAX_ROWS = 200
HEADERS = ("isin", "name", "quantity", "value", "average_cost")
MAPPING = GenericCsvMapping(columns={name: name for name in HEADERS})

_ISIN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


@dataclass(frozen=True)
class Row:
    """One line of the form, as typed."""

    isin: str = ""
    name: str = ""
    quantity: str = ""
    cost: str = ""
    """Average purchase price per unit (per 100 nominal for a bond)."""

    @property
    def is_blank(self) -> bool:
        return not (self.isin or self.name or self.quantity or self.cost)


@dataclass(frozen=True)
class RowError:
    """What is wrong: ``code`` is a ``web.error_*`` label, ``row`` is 1-based (0 for the form)."""

    code: str
    row: int = 0


def _tidy(row: Row) -> Row:
    return Row(
        isin=row.isin.strip().upper(),
        name=" ".join(row.name.split()),
        quantity=row.quantity.strip(),
        cost=row.cost.strip(),
    )


def _positive(text: str) -> float | None:
    """The number in ``text`` when it is finite and above zero (a comma may mark the decimals)."""
    try:
        number = float(text.replace(",", "."))
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def check(rows: list[Row]) -> tuple[list[Row], list[RowError]]:
    """The rows to keep (blank ones dropped, ISINs in capitals) and what is wrong with them."""
    kept = [tidy for tidy in map(_tidy, rows) if not tidy.is_blank]
    if not kept:
        return kept, [RowError("empty")]
    if len(kept) > MAX_ROWS:
        return kept, [RowError("too_many")]
    errors: list[RowError] = []
    seen: set[str] = set()
    for number, row in enumerate(kept, start=1):
        if not _ISIN.match(row.isin):
            errors.append(RowError("isin", number))
        elif row.isin in seen:
            errors.append(RowError("duplicate", number))
        seen.add(row.isin)
        if _positive(row.quantity) is None:
            errors.append(RowError("quantity", number))
        if _positive(row.cost) is None:
            errors.append(RowError("cost", number))
    return kept, errors


def to_csv(rows: list[Row]) -> str:
    """The checked ``rows`` as a comma-separated file with dots as decimal marks.

    The ``value`` column is left empty: the importer reads it as zero, which the
    pipeline takes as "to be valued from the market".
    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADERS)
    for row in rows:
        quantity = _positive(row.quantity)
        cost = _positive(row.cost)
        assert quantity is not None and cost is not None, "to_csv takes rows that passed check"
        writer.writerow([row.isin, row.name, repr(quantity), "", repr(cost)])
    return out.getvalue()
