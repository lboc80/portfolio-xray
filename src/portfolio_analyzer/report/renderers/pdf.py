"""The report as a PDF (A4 portrait, DejaVu fonts, navy tables).

The layout follows the look of the original report: a cover with the contents
and the disclaimer, one numbered divider page per section, console-style text
in monospace, tables with a navy header, zebra rows and set-apart rows, and
every chart on a page of its own.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from portfolio_analyzer.report.i18n import Translator
from portfolio_analyzer.report.model import (
    Bullets,
    Callout,
    Chart,
    Document,
    Heading,
    Section,
)
from portfolio_analyzer.report.model import Paragraph as ParagraphBlock
from portfolio_analyzer.report.model import Preformatted as PreformattedBlock
from portfolio_analyzer.report.model import Table as TableBlock
from portfolio_analyzer.report.renderers.base import Renderer

__all__ = ["PdfRenderer"]

NAVY = colors.HexColor("#1f3a5f")
GRID = colors.HexColor("#cccccc")
ZEBRA = colors.HexColor("#f4f6f8")
HIGHLIGHT = colors.HexColor("#f7e7b4")
TOTAL = colors.HexColor("#dde3ea")
INFO = colors.HexColor("#e8eef5")
GREY = colors.HexColor("#808080")
DIM_GREY = colors.HexColor("#696969")

MARGIN = 40.0
_ALIGN: dict[str, Any] = {"left": TA_LEFT, "right": TA_RIGHT, "center": TA_CENTER}
TEXT_COLUMNS = 100
"""Wrap column of the monospace text."""
ROWS_PER_PAGE = 48
CHART_DPI = 150

_FONTS = {
    "DejaVuSans": "DejaVuSans.ttf",
    "DejaVuSans-Bold": "DejaVuSans-Bold.ttf",
    "DejaVuSans-Oblique": "DejaVuSans-Oblique.ttf",
    "DejaVuSans-BoldOblique": "DejaVuSans-BoldOblique.ttf",
    "DejaVuSansMono": "DejaVuSansMono.ttf",
    "DejaVuSansMono-Bold": "DejaVuSansMono-Bold.ttf",
}


def _register_fonts() -> None:
    """The DejaVu family ships with matplotlib, so no font file is bundled."""
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    registered = set(pdfmetrics.getRegisteredFontNames())
    for name, file in _FONTS.items():
        if name not in registered:
            pdfmetrics.registerFont(TTFont(name, str(folder / file)))
    pdfmetrics.registerFontFamily(
        "DejaVuSans",
        normal="DejaVuSans",
        bold="DejaVuSans-Bold",
        italic="DejaVuSans-Oblique",
        boldItalic="DejaVuSans-BoldOblique",
    )


def _style(name: str, **kw: Any) -> ParagraphStyle:
    base: dict[str, Any] = {"fontName": "DejaVuSans", "fontSize": 9, "leading": 12.5}
    return ParagraphStyle(name, **{**base, **kw})


STYLES = {
    "body": _style("body", spaceAfter=6),
    "h1": _style("h1", fontName="DejaVuSans-Bold", fontSize=12, leading=16, spaceAfter=6),
    "h2": _style(
        "h2", fontName="DejaVuSans-Bold", fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=4
    ),
    "h3": _style(
        "h3", fontName="DejaVuSans-Bold", fontSize=9, leading=12, spaceBefore=6, spaceAfter=3
    ),
    "section": _style(
        "section", fontName="DejaVuSansMono-Bold", fontSize=10, leading=14, spaceAfter=6
    ),
    "mono": _style("mono", fontName="DejaVuSansMono", fontSize=7.5, leading=9.6),
    "bullet": _style("bullet", leftIndent=14, bulletIndent=3, spaceAfter=2),
    "callout": _style("callout", fontSize=8.5, leading=11.5),
    "table_title": _style(
        "table_title", fontName="DejaVuSans-Bold", fontSize=11, leading=14, spaceAfter=3
    ),
    "note": _style("note", fontSize=6.5, leading=8.5, textColor=DIM_GREY, spaceAfter=4),
    "caption": _style(
        "caption", fontName="DejaVuSans-Oblique", fontSize=7.5, leading=10, textColor=DIM_GREY
    ),
    "cover_title": _style(
        "cover_title", fontName="DejaVuSans-Bold", fontSize=24, leading=30, alignment=TA_CENTER
    ),
    "cover_subtitle": _style(
        "cover_subtitle",
        fontName="DejaVuSans-Bold",
        fontSize=40,
        leading=48,
        alignment=TA_CENTER,
        textColor=colors.navy,
    ),
    "cover_fact": _style(
        "cover_fact", fontSize=11, leading=16, alignment=TA_CENTER, textColor=GREY
    ),
    "cover_contents": _style("cover_contents", fontName="DejaVuSansMono", fontSize=9, leading=12),
    "cover_disclaimer": _style(
        "cover_disclaimer",
        fontName="DejaVuSans-Oblique",
        fontSize=8,
        leading=11,
        alignment=TA_CENTER,
        textColor=GREY,
    ),
}


class _Divider(Flowable):
    """The page that opens a section: a big faded number and the title."""

    def __init__(self, number: int, title: str) -> None:
        super().__init__()
        self.number, self.title = number, title
        self.width = self.height = 0.0

    def wrap(self, avail_width: float, avail_height: float) -> tuple[float, float]:
        self.width, self.height = avail_width, avail_height - 8
        return self.width, self.height

    def draw(self) -> None:
        canvas = self.canv
        canvas.saveState()
        canvas.setFillColor(colors.navy)
        canvas.setFillAlpha(0.25)
        canvas.setFont("DejaVuSans-Bold", 80)
        canvas.drawCentredString(self.width / 2, self.height * 0.5, str(self.number))
        canvas.setFillAlpha(1)
        canvas.setFillColor(colors.black)
        canvas.setFont("DejaVuSans-Bold", 20)
        canvas.drawCentredString(self.width / 2, self.height * 0.4, self.title)
        canvas.restoreState()


def wrap_line(line: str, width: int = TEXT_COLUMNS) -> list[str]:
    """Break ``line`` at spaces to ``width`` columns; continuation lines are
    indented two more spaces. A word longer than the width is cut."""
    if len(line) <= width:
        return [line]
    prefix = " " * (len(line) - len(line.lstrip(" ")) + 2)
    out: list[str] = []
    current = ""
    for word in line.split(" "):
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= width:
            current = candidate
        else:
            if current:
                out.append(current)
            current = prefix + word
    if current:
        out.append(current)
    final: list[str] = []
    for piece in out:
        while len(piece) > width:
            final.append(piece[:width])
            piece = prefix + piece[width:]
        final.append(piece)
    return final


def _text(value: object) -> str:
    return escape(str(value)).replace("\n", "<br/>")


class PdfRenderer(Renderer):
    """Writes ``path`` (a ``.pdf`` file)."""

    def __init__(self, path: Path, translator: Translator) -> None:
        _register_fonts()
        self.path = path
        self.t = translator
        self._story: list[Flowable] = []
        self._section = 0
        self._header_end = -1
        self._title = ""
        self.pages = 0
        """Page count of the file written."""

    # ----------------------------------------------------------- boundaries
    def begin(self, document: Document) -> None:
        self._title = document.title
        s = STYLES
        story = self._story
        story.append(Spacer(1, 150))
        story.append(Paragraph(_text(document.title), s["cover_title"]))
        if document.subtitle:
            story += [Spacer(1, 8), Paragraph(_text(document.subtitle), s["cover_subtitle"])]
        story.append(Spacer(1, 14))
        for line in document.facts:
            story.append(Paragraph(_text(line), s["cover_fact"]))
        story.append(Spacer(1, 50))
        story.append(Preformatted(self._contents(document), s["cover_contents"]))
        story.append(Spacer(1, 70))
        story.append(Paragraph(_text(document.disclaimer), s["cover_disclaimer"]))
        story.append(PageBreak())

    def _contents(self, document: Document) -> str:
        width = max((len(s.title) for s in document.sections), default=0)
        lines = [self.t("pdf.contents"), ""]
        for number, section in enumerate(document.sections, start=1):
            line = f"  {number}.  {section.title:<{width}}"
            if section.summary:
                line += f"  — {section.summary}"
            lines.append(line)
        return "\n".join(lines)

    def end(self, document: Document) -> None:
        while self._story and isinstance(self._story[-1], PageBreak):
            self._story.pop()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        footer = self._footer
        doc = SimpleDocTemplate(
            str(self.path),
            pagesize=A4,
            leftMargin=MARGIN,
            rightMargin=MARGIN,
            topMargin=MARGIN,
            bottomMargin=MARGIN + 6,
            title=document.title,
        )
        doc.build(self._story, onLaterPages=footer)
        self.pages = doc.page

    def _footer(self, canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("DejaVuSans", 6.5)
        canvas.setFillColor(GREY)
        canvas.drawRightString(A4[0] - MARGIN, 22, self.t("pdf.page", n=doc.page))
        canvas.restoreState()

    def begin_section(self, section: Section) -> None:
        self._section += 1
        title = self.t("pdf.section", n=self._section, title=section.title)
        self._story += [
            _Divider(self._section, section.title),
        ]
        self._break()
        self._story.append(Paragraph(_text(title), STYLES["section"]))
        self._header_end = len(self._story)

    def _break(self) -> None:
        """A page break, unless the page is already empty."""
        if self._story and not isinstance(self._story[-1], PageBreak):
            self._story.append(PageBreak())

    def end_section(self, section: Section) -> None:
        self._break()

    # --------------------------------------------------------------- blocks
    def heading(self, block: Heading) -> None:
        self._story.append(Paragraph(_text(block.text), STYLES[f"h{block.level}"]))

    def paragraph(self, block: ParagraphBlock) -> None:
        self._story.append(Paragraph(_text(block.text), STYLES["body"]))

    def bullets(self, block: Bullets) -> None:
        if block.title:
            self._story.append(Paragraph(f"<b>{_text(block.title)}</b>", STYLES["body"]))
        for item in block.items:
            self._story.append(Paragraph(_text(item), STYLES["bullet"], bulletText="•"))
        self._story.append(Spacer(1, 4))

    def preformatted(self, block: PreformattedBlock) -> None:
        lines = [part for raw in block.text.splitlines() or [""] for part in wrap_line(raw)]
        self._story += [
            Preformatted("\n".join(lines), STYLES["mono"]),
            Spacer(1, 6),
        ]

    def callout(self, block: Callout) -> None:
        background = HIGHLIGHT if block.kind == "warning" else INFO
        edge = colors.HexColor("#b8860b") if block.kind == "warning" else NAVY
        box = Table([[Paragraph(_text(block.text), STYLES["callout"])]], colWidths=[_width()])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), background),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        self._story += [box, Spacer(1, 6)]

    def table(self, block: TableBlock) -> None:
        rows = block.rows or ()
        chunks = [rows[i : i + ROWS_PER_PAGE] for i in range(0, max(len(rows), 1), ROWS_PER_PAGE)]
        widths = _column_widths(block)
        for k, chunk in enumerate(chunks):
            if len(chunks) > 1:
                self._break()  # a long table takes whole pages
            else:
                self._story.append(CondPageBreak(120))
            if block.title:
                suffix = f"  ({k + 1}/{len(chunks)})" if len(chunks) > 1 else ""
                self._story.append(Paragraph(_text(block.title + suffix), STYLES["table_title"]))
            if block.note and k == 0:
                self._story.append(Paragraph(_text(block.note), STYLES["note"]))
            self._story += [_grid(block, chunk, widths), Spacer(1, 8)]

    def chart(self, block: Chart) -> None:
        figure = block.draw()
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=CHART_DPI, bbox_inches="tight")
        plt.close(figure)
        buffer.seek(0)
        width, height = _image_size(buffer)
        scale = min(_width() / width, (A4[1] - 2 * MARGIN - 60) / height)
        buffer.seek(0)
        image = Image(buffer, width=width * scale, height=height * scale)
        if len(self._story) != self._header_end:  # right after the section title: same page
            self._break()
        self._story.append(image)
        if block.caption:
            self._story += [Spacer(1, 4), Paragraph(_text(block.caption), STYLES["caption"])]
        self._break()


# ------------------------------------------------------------------ helpers
def _width() -> float:
    return A4[0] - 2 * MARGIN


def _image_size(buffer: io.BytesIO) -> tuple[float, float]:
    from reportlab.lib.utils import ImageReader

    return ImageReader(buffer).getSize()


def _column_widths(block: TableBlock) -> list[float]:
    """Widths proportional to the longest cell of each column, filling the page
    (no column narrower than its header's longest word, none wider than half)."""
    size = 6.8
    natural: list[float] = []
    for i, column in enumerate(block.columns):
        cells = [column.label, *[row.cells[i] for row in block.rows]]
        widest = max(
            (stringWidth(line, "DejaVuSans-Bold", size) for c in cells for line in c.split("\n")),
            default=0.0,
        )
        natural.append(widest + 8)
    available = _width()
    total = sum(natural)
    scaled = [w * available / total for w in natural]
    floor = [
        max(stringWidth(word, "DejaVuSans-Bold", size) for word in c.label.split() or [""]) + 8
        for c in block.columns
    ]
    return [max(w, f) if total > available else w for w, f in zip(scaled, floor, strict=True)]


def _grid(block: TableBlock, rows: Any, widths: list[float]) -> Table:

    def cell(text: str, column: int, *, bold: bool = False, header: bool = False) -> Paragraph:
        style = ParagraphStyle(
            "cell",
            fontName="DejaVuSans-Bold" if bold or header else "DejaVuSans",
            fontSize=6.8,
            leading=8.4,
            alignment=_ALIGN[block.columns[column].align],
            textColor=colors.white if header else colors.black,
        )
        return Paragraph(_text(text), style)

    data = [[cell(c.label, i, header=True) for i, c in enumerate(block.columns)]]
    for row in rows:
        data.append([cell(text, i, bold=row.total) for i, text in enumerate(row.cells)])
    if not rows:
        data.append([cell("", i) for i in range(len(block.columns))])
    commands: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.3, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    for r, row in enumerate(rows, start=1):
        if row.total:
            commands.append(("BACKGROUND", (0, r), (-1, r), TOTAL))
        elif row.highlight:
            commands.append(("BACKGROUND", (0, r), (-1, r), HIGHLIGHT))
        elif r % 2 == 0:
            commands.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
    grid = Table(data, colWidths=widths, repeatRows=1)
    grid.setStyle(TableStyle(commands))
    return grid
