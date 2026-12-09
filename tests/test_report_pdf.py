"""The PDF renderer: the file is a valid A4 PDF with the expected pages and text."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pypdf import PdfReader

from portfolio_analyzer.report.i18n import Translator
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
    table,
)
from portfolio_analyzer.report.renderers.pdf import PdfRenderer, wrap_line


def pie() -> Figure:
    fig = Figure(figsize=(6, 4))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.pie([60, 40], labels=["World", "Bonds"])
    return fig


def document(language: str = "en", *, rows: int = 3) -> Document:
    weights = table(
        ["Fund", Column("Weight", "right")],
        [[f"Fund {i}", f"{i}.0%"] for i in range(rows)] + [["Total", "100%"]],
        highlight=[1],
        total=[rows],
        title="Allocation",
        note="Weights at the as-of date.",
    )
    return Document(
        title="Portfolio analysis",
        subtitle="TEST",
        as_of=date(2026, 1, 31),
        language=language,
        disclaimer="Not advice.",
        facts=("Generated on 31/01/2026", "Portfolio: EUR 10,000.00"),
        sections=(
            Section(
                "alloc",
                "Allocation",
                (
                    Heading("Weights", 2),
                    Paragraph("Città, più è meglio & <tag>"),
                    Bullets(("one", "two"), title="Notes"),
                    Preformatted("  a   b\n" + "x" * 150),
                    Callout("Careful.", "warning"),
                    weights,
                    Chart("pie", "Pie", pie, caption="A chart."),
                ),
                summary="where the money is",
            ),
            Section("risk", "Risk", (Paragraph("Volatility is 12%."),)),
        ),
    )


def render(tmp_path: Path, doc: Document | None = None, language: str = "en") -> PdfReader:
    path = tmp_path / "out" / "report.pdf"
    renderer = PdfRenderer(path, Translator(language))
    renderer.render(doc or document(language))
    reader = PdfReader(path)
    assert renderer.pages == len(reader.pages)
    return reader


def text(reader: PdfReader) -> str:
    return "\n".join(page.extract_text() for page in reader.pages)


def test_the_file_is_a_pdf_with_cover_dividers_and_a_chart_page(tmp_path: Path) -> None:
    reader = render(tmp_path)
    # cover, divider 1, body, chart, divider 2, body
    assert len(reader.pages) == 6
    first = reader.pages[0]
    assert abs(float(first.mediabox.width) - 595.27) < 1
    assert abs(float(first.mediabox.height) - 841.89) < 1
    cover = first.extract_text()
    assert "Portfolio analysis" in cover
    assert "TEST" in cover
    assert "Portfolio: EUR 10,000.00" in cover
    assert "Not advice." in cover
    assert "1.  Allocation" in cover
    assert "where the money is" in cover
    assert "2.  Risk" in cover


def test_text_tables_and_accents_are_extractable(tmp_path: Path) -> None:
    body = text(render(tmp_path))
    assert "Città, più è meglio & <tag>" in body
    assert "Allocation" in body
    assert "Fund 1" in body
    assert "100%" in body
    assert "Weights at the as-of date." in body
    assert "Careful." in body
    assert "A chart." in body
    assert "Volatility is 12%." in body


def test_a_long_table_is_split_into_numbered_pages(tmp_path: Path) -> None:
    body = text(render(tmp_path, document(rows=100)))
    assert "Allocation (1/3)" in body
    assert "Allocation (3/3)" in body
    assert "Fund 99" in body


def test_italian_labels(tmp_path: Path) -> None:
    reader = render(tmp_path, language="it")
    assert "CONTENUTO" in reader.pages[0].extract_text()
    assert "Pagina 2" in reader.pages[1].extract_text()


def test_long_console_lines_are_wrapped(tmp_path: Path) -> None:
    lines = wrap_line("  " + "word " * 40, width=100)
    assert all(len(line) <= 100 for line in lines)
    assert lines[1].startswith("    ")
    assert wrap_line("short") == ["short"]
    assert all(len(line) <= 100 for line in wrap_line("x" * 250))
    body = text(render(tmp_path))
    assert "x" * 98 in body


def test_an_empty_table_and_a_document_without_sections_render(tmp_path: Path) -> None:
    empty = table(["A", "B"], [], title="Nothing")
    doc = Document(
        title="T",
        as_of=date(2026, 1, 1),
        language="en",
        disclaimer="d",
        sections=(Section("s", "S", (empty,)),),
    )
    assert "Nothing" in text(render(tmp_path, doc))
    bare = Document("T", date(2026, 1, 1), "en", "d", ())
    assert len(render(tmp_path, bare).pages) == 1
