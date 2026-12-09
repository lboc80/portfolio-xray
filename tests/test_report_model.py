"""The report document model and the renderer skeleton."""

from __future__ import annotations

from datetime import date
from typing import NoReturn

import pytest

from portfolio_analyzer.report.model import (
    Bullets,
    Callout,
    Chart,
    Column,
    Document,
    Heading,
    Paragraph,
    Preformatted,
    Section,
    Table,
    table,
)
from portfolio_analyzer.report.renderers import Renderer


def no_figure() -> NoReturn:
    raise AssertionError("a renderer without images must not draw")


def sample_table() -> Table:
    return table(["Fund", Column("Weight", "right")], [["World", "60%"], ["Total", "100%"]])


def sample_chart(key: str = "allocation") -> Chart:
    return Chart(key=key, title="Allocation", data=sample_table(), draw=no_figure)


def document(*sections: Section) -> Document:
    return Document(
        title="T", as_of=date(2026, 1, 1), language="en", disclaimer="d", sections=sections
    )


def test_table_helper_builds_columns_and_marks_rows() -> None:
    t = table(["A", Column("B", "right")], [[1, 2.5], ["x", None]], highlight=[1], title="T")
    assert [c.label for c in t.columns] == ["A", "B"]
    assert t.columns[1].align == "right"
    assert t.rows[0].cells == ("1", "2.5") and not t.rows[0].highlight
    assert t.rows[1].cells == ("x", "None") and t.rows[1].highlight
    assert t.title == "T"


def test_a_row_must_match_the_columns() -> None:
    with pytest.raises(ValueError, match="row 2 has 1 cells"):
        table(["A", "B"], [["1", "2"], ["only"]])
    with pytest.raises(ValueError, match="at least one column"):
        table([], [])


def test_keys_are_checked_and_unique() -> None:
    with pytest.raises(ValueError, match="section key"):
        Section(key="Bad Key", title="x", blocks=())
    with pytest.raises(ValueError, match="chart key"):
        sample_chart("has space")
    twice = Section(key="a", title="A", blocks=())
    with pytest.raises(ValueError, match="duplicate section"):
        document(twice, twice)
    one = Section(key="a", title="A", blocks=(sample_chart(),))
    two = Section(key="b", title="B", blocks=(sample_chart(),))
    with pytest.raises(ValueError, match="duplicate chart"):
        document(one, two)


class Recorder(Renderer):
    """Notes what it is asked to render."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def begin(self, document: Document) -> None:
        self.events.append("begin")

    def end(self, document: Document) -> None:
        self.events.append("end")

    def begin_section(self, section: Section) -> None:
        self.events.append(f"section:{section.key}")

    def heading(self, block: Heading) -> None:
        self.events.append(f"heading:{block.text}")

    def paragraph(self, block: Paragraph) -> None:
        self.events.append(f"paragraph:{block.text}")

    def bullets(self, block: Bullets) -> None:
        self.events.append(f"bullets:{len(block.items)}")

    def preformatted(self, block: Preformatted) -> None:
        self.events.append("preformatted")

    def callout(self, block: Callout) -> None:
        self.events.append(f"callout:{block.kind}")

    def table(self, block: Table) -> None:
        self.events.append(f"table:{len(block.rows)}")

    def chart(self, block: Chart) -> None:
        self.events.append(f"chart:{block.key}")


def test_the_renderer_walks_the_document_in_order() -> None:
    doc = document(
        Section(
            key="intro",
            title="Intro",
            blocks=(
                Heading("Intro", 1),
                Paragraph("Hello"),
                Bullets(("a", "b")),
                Callout("careful", "warning"),
            ),
        ),
        Section(
            key="data",
            title="Data",
            blocks=(sample_table(), sample_chart(), Preformatted("x  y")),
        ),
    )
    renderer = Recorder()
    renderer.render(doc)
    assert renderer.events == [
        "begin",
        "section:intro",
        "heading:Intro",
        "paragraph:Hello",
        "bullets:2",
        "callout:warning",
        "section:data",
        "table:2",
        "chart:allocation",
        "preformatted",
        "end",
    ]


def test_an_incomplete_renderer_cannot_be_instantiated() -> None:
    class Partial(Renderer):
        def heading(self, block: Heading) -> None:
            pass

    with pytest.raises(TypeError):
        Partial()  # type: ignore[abstract]
