"""The Markdown renderer, on a small document with one chart of each kind."""

from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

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
from portfolio_analyzer.report.renderers.chart_data import (
    BarData,
    LineData,
    MatrixData,
    PieData,
    extract,
    squeeze,
)
from portfolio_analyzer.report.renderers.markdown import MarkdownOptions, MarkdownRenderer


def new_figure() -> Figure:
    fig = Figure(figsize=(4, 3))
    FigureCanvasAgg(fig)
    return fig


def pie() -> Figure:
    fig = new_figure()
    ax = fig.add_subplot()
    ax.pie([60, 40], labels=["World", "Bonds"], autopct="%1.1f%%")
    ax.set_title("Allocation")
    return fig


def bars() -> Figure:
    fig = new_figure()
    ax = fig.add_subplot()
    ax.barh(["Apple", "Toyota"], [3.0, 1.5])
    ax.set_xlabel("% of portfolio")
    ax.set_title("Top holdings")
    return fig


def lines() -> Figure:
    fig = new_figure()
    ax = fig.add_subplot()
    x = np.arange(30)
    ax.plot(x, x**2, label="P50")
    ax.plot(x, x * 3, label="P5")
    ax.set_xlabel("Year")
    ax.set_title("Fan")
    return fig


def heatmap() -> Figure:
    fig = new_figure()
    ax = fig.add_subplot()
    ax.imshow([[1, 0.5], [0.5, 1]])
    ax.set_xticks([0, 1], ["A", "B"])
    ax.set_yticks([0, 1], ["A", "B"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, "1.0" if i == j else "0.5")
    ax.set_title("Overlap")
    return fig


def document() -> Document:
    return Document(
        title="Portfolio analysis",
        subtitle="As of 2026-01-01",
        as_of=date(2026, 1, 1),
        language="en",
        disclaimer="Not advice.",
        facts=("Value: EUR 1,000", "3 funds"),
        sections=(
            Section(
                key="intro",
                title="Intro",
                blocks=(
                    Heading("Overview", 2),
                    Paragraph("Some text."),
                    Bullets(("one", "two"), title="Strengths"),
                    Callout("careful", "warning"),
                    Callout("fyi"),
                    Preformatted("a   b\n  c\n"),
                    table(
                        ["Fund", Column("Weight", "right")],
                        [["World | core", "60%"], ["Total", "100%"]],
                        highlight=[1],
                        title="Weights",
                        note="Small print",
                    ),
                ),
            ),
            Section(
                key="charts",
                title="Charts",
                blocks=(
                    Chart("alloc", "Allocation", pie),
                    Chart("top", "Top holdings", bars),
                    Chart("fan", "Fan", lines, caption="Percentiles"),
                    Chart("overlap", "Overlap", heatmap),
                ),
            ),
        ),
    )


def render(tmp_path: Path, **options: object) -> tuple[str, MarkdownRenderer]:
    renderer = MarkdownRenderer(
        tmp_path / "report.md",
        Translator("en"),
        MarkdownOptions(**options),  # type: ignore[arg-type]
    )
    renderer.render(document())
    return (tmp_path / "report.md").read_text(encoding="utf-8"), renderer


def test_text_blocks_and_tables(tmp_path: Path) -> None:
    md, _ = render(tmp_path)
    assert md.startswith("# Portfolio analysis\n\nAs of 2026-01-01\n")
    assert "Value: EUR 1,000  \n3 funds  \n\n> Not advice." in md
    assert "- 1. Intro" in md and "- 2. Charts" in md
    assert "\n## 1. Intro" in md and "\n## 2. Charts" in md
    assert "### Overview" in md
    assert "**Strengths**\n\n- one\n- two" in md
    assert "> [!WARNING]\n> careful" in md and "> [!NOTE]\n> fyi" in md
    assert "```text\na   b\n  c\n```" in md
    assert "### Weights" in md
    assert "| Fund | Weight |\n|---|---:|" in md
    assert "| World \\| core | 60% |" in md  # a pipe in a cell is escaped
    assert "| **Total** | **100%** |" in md  # highlighted row in bold
    assert "*Small print*" in md


def test_charts_are_written_as_mermaid_table_and_image(tmp_path: Path) -> None:
    md, renderer = render(tmp_path)
    assert 'pie title Allocation\n    "World" : 60\n    "Bonds" : 40' in md
    assert "| Item | % |" in md and "| World | 60.0% |" in md
    assert "xychart-beta horizontal" in md  # a single-series bar chart
    # barh draws the first bar at the bottom; the table reads top-down
    assert md.index("Toyota") < md.index("Apple")
    assert "xychart-beta\n" in md and "line [" in md  # lines
    assert "| Year | P50 | P5 |" in md
    assert "| A | 1.0 | 0.5 |" in md  # the heat map is a table, no diagram
    assert md.count("```mermaid") == 3
    assert "![Allocation](report_charts/alloc.png)" in md
    assert "*Percentiles*" in md
    assert (tmp_path / "report_charts" / "fan.png").stat().st_size > 0
    assert renderer.written[0] == tmp_path / "report.md"
    assert len(renderer.written) == 5  # the file and four images


def test_options_turn_features_off(tmp_path: Path) -> None:
    md, renderer = render(tmp_path, mermaid=False, png=False)
    assert "```mermaid" not in md and "![" not in md
    assert not (tmp_path / "report_charts").exists()
    assert renderer.written == [tmp_path / "report.md"]
    assert "| Item | % |" in md  # the tables stay


def test_images_can_be_embedded_and_everything_zipped(tmp_path: Path) -> None:
    md, renderer = render(tmp_path, png_base64=True)
    assert "![Allocation](data:image/png;base64," in md
    assert list((tmp_path / "report_charts").glob("*.png")) == []

    md, renderer = render(tmp_path, zip=True)
    archive = renderer.written[-1]
    assert archive.name == "report_md.zip"
    with zipfile.ZipFile(archive) as z:
        assert "report.md" in z.namelist()
        assert "report_charts/alloc.png" in z.namelist()


def test_italian_labels(tmp_path: Path) -> None:
    renderer = MarkdownRenderer(tmp_path / "r.md", Translator("it"))
    renderer.render(document())
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "**Indice**" in md and "| Voce | % |" in md


def test_extraction_reads_the_figures() -> None:
    t = Translator("en")
    fig = pie()
    fig.draw_without_rendering()
    (found,) = extract(fig, t)
    assert isinstance(found.data, PieData) and found.data.values == pytest.approx((60, 40))

    fig = bars()
    fig.draw_without_rendering()
    (found,) = extract(fig, t)
    assert isinstance(found.data, BarData) and found.data.horizontal
    assert found.data.categories == ("Toyota", "Apple")

    fig = lines()
    fig.draw_without_rendering()
    (found,) = extract(fig, t)
    assert isinstance(found.data, LineData) and [n for n, _ in found.data.series] == ["P50", "P5"]

    fig = heatmap()
    fig.draw_without_rendering()
    (found,) = extract(fig, t)
    assert isinstance(found.data, MatrixData) and found.data.rows[0] == ("A", "1.0", "0.5")


def test_a_chart_without_recognisable_data_still_renders(tmp_path: Path) -> None:
    def blank() -> Figure:
        return new_figure()

    doc = Document(
        title="T",
        as_of=date(2026, 1, 1),
        language="en",
        disclaimer="d",
        sections=(Section("s", "S", (Chart("blank", "Nothing", blank),)),),
    )
    renderer = MarkdownRenderer(tmp_path / "r.md", Translator("en"))
    renderer.render(doc)
    assert "### Nothing" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_long_series_keep_their_extremes() -> None:
    y = np.sin(np.linspace(0, 40, 2000))
    keep = squeeze(y, 60)
    assert 0 in keep and 1999 in keep
    assert y.argmin() in keep or y[keep].min() == pytest.approx(y.min(), abs=0.01)
    assert len(keep) <= 62
    assert squeeze(np.arange(100), 60) == sorted({*range(0, 100, 5), 99})
