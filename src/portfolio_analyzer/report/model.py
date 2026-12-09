"""The report as data: sections made of blocks, with no output format in sight.

Report sections build a :class:`Document` out of these frozen blocks; a
renderer (``report/renderers``) turns it into a PDF, a Markdown file or
anything else. Texts are final: already translated and already formatted, so a
renderer only lays them out.

A :class:`Chart` is the function that draws a figure; a format that cannot
embed images reads the numbers back from the figure.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "Align",
    "Block",
    "Bullets",
    "Callout",
    "Chart",
    "Column",
    "Document",
    "Heading",
    "Paragraph",
    "Preformatted",
    "Row",
    "Section",
    "Table",
    "table",
]

Align = Literal["left", "right", "center"]
_KEY = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _check_key(key: str, what: str) -> None:
    if not _KEY.match(key):
        raise ValueError(f"{what} key {key!r}: use lower-case letters, digits, '-' and '_'")


# ---------------------------------------------------------------------- blocks
@dataclass(frozen=True)
class Heading:
    text: str
    level: Literal[1, 2, 3] = 2
    """1 is a section title, 2 and 3 are sub-headings inside it."""


@dataclass(frozen=True)
class Paragraph:
    text: str


@dataclass(frozen=True)
class Bullets:
    items: tuple[str, ...]
    title: str | None = None


@dataclass(frozen=True)
class Preformatted:
    """Text whose line breaks and spacing are the layout (monospace)."""

    text: str


@dataclass(frozen=True)
class Callout:
    """A remark set apart from the text: ``warning`` for things to be careful
    about, ``info`` for context."""

    text: str
    kind: Literal["info", "warning"] = "info"


@dataclass(frozen=True)
class Column:
    label: str
    align: Align = "left"


@dataclass(frozen=True)
class Row:
    cells: tuple[str, ...]
    highlight: bool = False
    """Set apart from the others (e.g. a fund of interest)."""
    total: bool = False
    """A closing row (totals), in bold on a darker background."""


@dataclass(frozen=True)
class Table:
    columns: tuple[Column, ...]
    rows: tuple[Row, ...]
    title: str | None = None
    note: str | None = None
    """Small print under the table."""

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("a table needs at least one column")
        for number, row in enumerate(self.rows, start=1):
            if len(row.cells) != len(self.columns):
                raise ValueError(
                    f"row {number} has {len(row.cells)} cells, the table has"
                    f" {len(self.columns)} columns"
                )


@dataclass(frozen=True)
class Chart:
    key: str
    """Stable identifier, also the file name of the image (``<key>.png``)."""
    title: str
    draw: Callable[[], Figure]
    """Builds the figure (a fresh one on every call)."""
    caption: str | None = None

    def __post_init__(self) -> None:
        _check_key(self.key, "chart")


Block = Heading | Paragraph | Bullets | Preformatted | Callout | Table | Chart


# ------------------------------------------------------------------- structure
@dataclass(frozen=True)
class Section:
    key: str
    """Stable identifier: what ``report.sections`` in the configuration names."""
    title: str
    blocks: tuple[Block, ...]
    summary: str | None = None
    """One line saying what the section covers (shown in the contents)."""

    def __post_init__(self) -> None:
        _check_key(self.key, "section")


@dataclass(frozen=True)
class Document:
    title: str
    as_of: date
    language: str
    disclaimer: str
    sections: tuple[Section, ...]
    subtitle: str | None = None
    facts: tuple[str, ...] = ()
    """Lines under the title: what was analysed (value, number of funds...)."""

    def __post_init__(self) -> None:
        if repeated := _repeated(s.key for s in self.sections):
            raise ValueError(f"duplicate section keys: {repeated}")
        charts = (b.key for s in self.sections for b in s.blocks if isinstance(b, Chart))
        if repeated := _repeated(charts):
            raise ValueError(f"duplicate chart keys: {repeated}")


def _repeated(keys: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    repeated: set[str] = set()
    for key in keys:
        (repeated if key in seen else seen).add(key)
    return sorted(repeated)


# --------------------------------------------------------------------- helpers
def table(
    columns: Sequence[str | Column],
    rows: Iterable[Sequence[object]],
    *,
    highlight: Iterable[int] = (),
    total: Iterable[int] = (),
    title: str | None = None,
    note: str | None = None,
) -> Table:
    """A :class:`Table` from plain values.

    ``columns`` are labels (left-aligned) or :class:`Column` objects;
    ``rows`` hold anything printable (shown with ``str``); ``highlight`` lists
    the 0-based indices of the rows to set apart, ``total`` those of the
    closing rows.
    """
    marked, closing = set(highlight), set(total)
    return Table(
        columns=tuple(c if isinstance(c, Column) else Column(c) for c in columns),
        rows=tuple(
            Row(tuple(str(v) for v in values), highlight=i in marked, total=i in closing)
            for i, values in enumerate(rows)
        ),
        title=title,
        note=note,
    )
