"""The report as a Markdown file.

Sections become ``##`` headings; console-style text goes in ``text`` fences;
tables are Markdown tables (numeric columns right-aligned, highlighted rows in
bold). Every chart is written three ways: a Mermaid diagram where the kind
allows it (pie, single-series bars, lines), a table with its numbers, and a PNG
next to the file (``<name>_charts/``), optionally embedded as base64. The
numbers are read back from the figure itself (see :mod:`.chart_data`).
"""

from __future__ import annotations

import base64
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from portfolio_xray.report.i18n import Translator
from portfolio_xray.report.model import (
    Bullets,
    Callout,
    Chart,
    Document,
    Heading,
    Paragraph,
    Preformatted,
    Section,
    Table,
)
from portfolio_xray.report.renderers.base import Renderer
from portfolio_xray.report.renderers.chart_data import (
    BarData,
    ChartData,
    LineData,
    MatrixData,
    PieData,
    extract,
    one_line,
)

__all__ = ["MarkdownOptions", "MarkdownRenderer"]

_ALIGN = {"left": "---", "right": "---:", "center": ":---:"}


@dataclass(frozen=True)
class MarkdownOptions:
    mermaid: bool = True
    """Mermaid diagrams where the chart kind allows it."""
    png: bool = True
    """Write each chart as a PNG next to the file."""
    png_base64: bool = False
    """Embed the PNGs in the file instead of linking them (a heavy file)."""
    max_line_points: int = 60
    """Points of a line chart written to its table."""
    zip: bool = False
    """Also write ``<name>_md.zip`` with the file and its images."""


class MarkdownRenderer(Renderer):
    """Writes ``path`` (a ``.md`` file); charts go in ``<stem>_charts/``."""

    def __init__(
        self,
        path: Path,
        translator: Translator,
        options: MarkdownOptions | None = None,
    ) -> None:
        self.path = path
        self.t = translator
        self.options = options or MarkdownOptions()
        self.charts_dir = path.with_name(path.stem + "_charts")
        self.written: list[Path] = []
        """Every file produced (the document, the images, the zip)."""
        self._head: list[str] = []
        self._body: list[str] = []
        self._section = 0
        self._chart_count = 0

    # ----------------------------------------------------------- boundaries
    def begin(self, document: Document) -> None:
        t = self.t
        head = [f"# {document.title}", ""]
        if document.subtitle:
            head += [document.subtitle, ""]
        head += [f"{line}  " for line in document.facts]
        head += ["", f"> {document.disclaimer}", "", f"**{t('markdown.contents')}**", ""]
        for number, section in enumerate(document.sections, start=1):
            head.append(f"- {self._section_title(number, section)}")
        if self.options.png and not self.options.png_base64:
            head += ["", f"> {one_line(t('markdown.charts_note', folder=self.charts_dir.name))}"]
        self._head = head

    def end(self, document: Document) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self._head + self._body) + "\n", encoding="utf-8")
        self.written.insert(0, self.path)
        if self.options.zip:
            archive = self.path.with_name(self.path.stem + "_md.zip")
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for file in self.written:
                    z.write(file, file.relative_to(self.path.parent))
            self.written.append(archive)

    def begin_section(self, section: Section) -> None:
        self._section += 1
        self._body += ["", f"## {self._section_title(self._section, section)}"]

    def _section_title(self, number: int, section: Section) -> str:
        return self.t("markdown.section", n=number, title=section.title)

    # --------------------------------------------------------------- blocks
    def heading(self, block: Heading) -> None:
        self._body += ["", f"{'#' * (block.level + 1)} {block.text}"]

    def paragraph(self, block: Paragraph) -> None:
        self._body += ["", block.text]

    def bullets(self, block: Bullets) -> None:
        self._body.append("")
        if block.title:
            self._body += [f"**{block.title}**", ""]
        self._body += [f"- {item}" for item in block.items]

    def preformatted(self, block: Preformatted) -> None:
        self._body += ["", "```text", block.text.rstrip("\n"), "```"]

    def callout(self, block: Callout) -> None:
        kind = "WARNING" if block.kind == "warning" else "NOTE"
        self._body += ["", f"> [!{kind}]", *[f"> {line}" for line in block.text.splitlines()]]

    def table(self, block: Table) -> None:
        self._body.append("")
        if block.title:
            self._body += [f"### {one_line(block.title)}", ""]
        self._body += _table(
            [c.label for c in block.columns],
            [list(r.cells) for r in block.rows],
            [_ALIGN[c.align] for c in block.columns],
            bold=[r.highlight or r.total for r in block.rows],
        )
        if block.note:
            self._body += ["", f"*{one_line(block.note)}*"]

    def chart(self, block: Chart) -> None:
        self._chart_count += 1
        figure = block.draw()
        figure.draw_without_rendering()  # axis labels exist only after drawing
        title = one_line(block.title) or self.t("markdown.chart_n", n=self._chart_count)
        self._body += ["", f"### {title}"]
        for found in extract(figure, self.t, self.options.max_line_points):
            if found.title and found.title != one_line(block.title):
                self._body += ["", f"**{found.title}**"]
            self._body.append("")
            if self.options.mermaid and (
                diagram := _mermaid(found.title or block.title, found.data, self.t)
            ):
                self._body += [*diagram, ""]
            self._body += _data_table(found.data, self.t)
        if self.options.png:
            self._body += ["", self._image(figure, block)]
        plt.close(figure)
        if block.caption:
            self._body += ["", f"*{one_line(block.caption)}*"]

    def _image(self, figure: Any, block: Chart) -> str:
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        file = self.charts_dir / f"{block.key}.png"
        figure.savefig(file, dpi=110, bbox_inches="tight")
        alt = one_line(block.title).replace("[", "(").replace("]", ")") or "chart"
        if self.options.png_base64:
            encoded = base64.b64encode(file.read_bytes()).decode()
            file.unlink()
            return f"![{alt}](data:image/png;base64,{encoded})"
        self.written.append(file)
        return f"![{alt}]({self.charts_dir.name}/{file.name})"


# ----------------------------------------------------------------- tables
def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _table(
    header: list[str], rows: list[list[str]], aligns: list[str], bold: list[bool] | None = None
) -> list[str]:
    lines = [
        "| " + " | ".join(_cell(h) or " " for h in header) + " |",
        "|" + "|".join(aligns) + "|",
    ]
    for i, row in enumerate(rows):
        cells = [_cell(c) for c in row]
        if bold and bold[i]:
            cells = [f"**{c}**" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _number(v: float) -> str:
    """A number without scientific notation or separators (Mermaid-safe)."""
    return "0" if not np.isfinite(v) else (f"{v:.0f}" if abs(v) >= 1000 else f"{v:.4g}")


def _readable(v: float) -> str:
    """A number for a table cell."""
    return "" if not np.isfinite(v) else (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}")


def _data_table(data: ChartData, t: Translator) -> list[str]:
    match data:
        case PieData():
            return _table(
                [t("markdown.item"), "%"],
                [[label, f"{v:.1f}%"] for label, v in zip(data.labels, data.values, strict=True)],
                ["---", "---:"],
            )
        case BarData():
            header = ["", *[name for name, _ in data.series]]
            rows = [
                [category, *[_readable(values[i]) for _, values in data.series]]
                for i, category in enumerate(data.categories)
            ]
            return _table(header, rows, ["---", *["---:"] * len(data.series)])
        case LineData():
            header = [data.x_label or "x", *[name for name, _ in data.series]]
            rows = [
                [x, *[_readable(values[i]) for _, values in data.series]]
                for i, x in enumerate(data.x)
            ]
            return _table(header, rows, ["---", *["---:"] * len(data.series)])
        case MatrixData():
            return _table(
                list(data.header),
                [list(r) for r in data.rows],
                ["---", *["---:"] * (len(data.header) - 1)],
            )


# ---------------------------------------------------------------- mermaid
def _label(text: object) -> str:
    """Mermaid does not accept double quotes inside labels."""
    return one_line(text).replace('"', "'")


def _mermaid(title: object, data: ChartData, t: Translator) -> list[str] | None:
    """A Mermaid diagram for the chart, or ``None`` when the kind does not fit
    (multi-series bars overlap in Mermaid; a table reads better)."""
    match data:
        case PieData():
            lines = ["```mermaid", f"pie title {_label(title) or t('markdown.pie_title')}"]
            lines += [
                f'    "{_label(label)}" : {_number(v)}'
                for label, v in zip(data.labels, data.values, strict=True)
            ]
            return [*lines, "```"]
        case BarData() if len(data.series) == 1:
            values = np.nan_to_num(np.asarray(data.series[0][1], dtype=float))
            low, high = min(0.0, float(values.min())), max(0.0, float(values.max()))
            margin = (high - low) * 0.05 or 1.0
            low = low - margin if low < 0 else low
            categories = ", ".join(f'"{_label(c)}"' for c in data.categories)
            return [
                "```mermaid",
                "xychart-beta" + (" horizontal" if data.horizontal else ""),
                f'    title "{_label(title)}"',
                f"    x-axis [{categories}]",
                f'    y-axis "{_label(data.axis)}" {_number(low)} --> {_number(high + margin)}',
                "    bar [" + ", ".join(_number(v) for v in values) + "]",
                "```",
            ]
        case LineData():
            every = np.nan_to_num(
                np.concatenate([np.asarray(v, dtype=float) for _, v in data.series])
            )
            low, high = float(every.min()), float(every.max())
            margin = (high - low) * 0.05 or 1.0
            x = ", ".join(f'"{c}"' for c in data.x)
            lines = [
                "```mermaid",
                "xychart-beta",
                f'    title "{_label(title)}"',
                f'    x-axis "{_label(data.x_label)}" [{x}]',
                f'    y-axis "{_label(data.y_label)}" '
                f"{_number(low - margin)} --> {_number(high + margin)}",
            ]
            for _, values in data.series:
                points = np.nan_to_num(np.asarray(values, dtype=float))
                lines.append("    line [" + ", ".join(_number(v) for v in points) + "]")
            return [*lines, "```"]
        case _:
            return None
