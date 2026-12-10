"""Read the numbers back from a matplotlib figure.

The Markdown output cannot show an image everywhere, so each chart is also
written as a table (and, where the kind allows it, as a Mermaid diagram). The
figure is the single source of what a chart shows: bars, pie wedges, lines and
heat-map cells are recognised and turned into small data classes.

Only the figure is read, never the code that drew it, so a chart that draws
something this module does not recognise simply yields no data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from portfolio_analyzer.report.i18n import Translator

__all__ = [
    "BarData",
    "ChartData",
    "Extracted",
    "LineData",
    "MatrixData",
    "PieData",
    "extract",
    "squeeze",
]


@dataclass(frozen=True)
class PieData:
    labels: tuple[str, ...]
    values: tuple[float, ...]
    """Percent of the whole."""


@dataclass(frozen=True)
class BarData:
    categories: tuple[str, ...]
    series: tuple[tuple[str, tuple[float, ...]], ...]
    axis: str
    """Label of the value axis."""
    horizontal: bool


@dataclass(frozen=True)
class LineData:
    x: tuple[str, ...]
    series: tuple[tuple[str, tuple[float, ...]], ...]
    x_label: str
    y_label: str


@dataclass(frozen=True)
class MatrixData:
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


ChartData = PieData | BarData | LineData | MatrixData


@dataclass(frozen=True)
class Extracted:
    title: str
    data: ChartData


def one_line(text: object) -> str:
    return " ".join(str(text).split())


def extract(fig: Figure, t: Translator, max_line_points: int = 60) -> list[Extracted]:
    """The recognisable charts of ``fig``, one per axes.

    ``fig`` must have been drawn already (axis labels exist only then).
    """
    from matplotlib.patches import Wedge

    suptitle = fig.get_suptitle()
    texts = [x.get_text() for x in fig.texts if x.get_text().strip()]
    found: list[Extracted] = []
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        title = one_line(ax.get_title() or suptitle or (texts[0] if texts else ""))
        if ax.images:
            if (matrix := _matrix(ax)) is not None:
                found.append(Extracted(title, matrix))
            continue
        wedges = [p for p in ax.patches if isinstance(p, Wedge)]
        if wedges:
            found.append(Extracted(title, _pie(ax, wedges, t)))
            continue
        if (bars := _bars(ax, t)) is not None:
            found.append(Extracted(title, bars))
            continue
        cloud = any(
            len(np.asarray(c.get_offsets())) > 1000
            for c in ax.collections
            if hasattr(c, "get_offsets")
        )
        lines = [ln for ln in ax.get_lines() if len(np.asarray(ln.get_xdata())) >= 10]
        if lines and not cloud:
            found.append(Extracted(title, _lines(ax, lines, t, max_line_points)))
    return found


def squeeze(y: Sequence[float] | np.ndarray, max_points: int) -> list[int]:
    """Indices to keep of a long series: the minimum and maximum of every
    interval, so peaks and troughs (the bottom of a drawdown) do not vanish."""
    n = len(y)
    if n <= 500:
        # short regular series (monthly Monte Carlo): evenly spaced points
        step = max(1, int(np.ceil((n - 1) / 20)))
        return sorted(set(range(0, n, step)) | {n - 1})
    if n <= max_points:
        return list(range(n))
    keep = {0, n - 1}
    values = np.asarray(y, dtype=float)
    for block in np.array_split(np.arange(n), max(1, max_points // 2)):
        chunk = values[block]
        if np.all(np.isnan(chunk)):
            continue
        keep.add(int(block[np.nanargmin(chunk)]))
        keep.add(int(block[np.nanargmax(chunk)]))
    return sorted(keep)


def _readable_x(x: Any) -> list[str]:
    x = np.asarray(x)
    if x.dtype.kind in "MO":
        try:
            return [str(pd.Timestamp(v).date()) for v in x]
        except (TypeError, ValueError):
            return [str(v) for v in x]
    return [f"{float(v):.4g}" for v in x]


def _bars(ax: Any, t: Translator) -> BarData | None:
    from matplotlib.container import BarContainer

    containers = [c for c in ax.containers if isinstance(c, BarContainer) and len(c.patches)]
    if not containers:
        return None
    first = containers[0].patches
    horizontal = all(abs(p.get_x()) < 1e-9 for p in first) and not all(
        abs(p.get_y()) < 1e-9 for p in first
    )
    if horizontal:
        ticks, labels = ax.get_yticks(), [x.get_text() for x in ax.get_yticklabels()]

        def centre(p: Any) -> float:
            return float(p.get_y() + p.get_height() / 2)

        def value(p: Any) -> float:
            return float(p.get_width())

        axis = ax.get_xlabel()
    else:
        ticks, labels = ax.get_xticks(), [x.get_text() for x in ax.get_xticklabels()]

        def centre(p: Any) -> float:
            return float(p.get_x() + p.get_width() / 2)

        def value(p: Any) -> float:
            return float(p.get_height())

        axis = ax.get_ylabel()

    def category(p: Any) -> str:
        if len(labels) and any(labels):
            return str(labels[int(np.argmin(np.abs(np.asarray(ticks) - centre(p))))])
        return f"{centre(p):g}"

    categories = [category(p) for p in first]
    series: list[tuple[str, list[float]]] = []
    for container in containers:
        name = container.get_label()
        name = name if name and not name.startswith("_") else (axis or t("markdown.value"))
        by_category = {category(p): value(p) for p in container.patches}
        series.append((name, [by_category.get(c, float("nan")) for c in categories]))
    if horizontal:  # barh draws the first bar at the bottom; the PDF reads top-down
        categories = categories[::-1]
        series = [(n, v[::-1]) for n, v in series]
    return BarData(tuple(categories), tuple((n, tuple(v)) for n, v in series), axis, horizontal)


def _pie(ax: Any, wedges: list[Any], t: Translator) -> PieData:
    labels = [x.get_text() for x in ax.texts if not x.get_text().strip().endswith("%")]
    if len(labels) != len(wedges):
        labels = [t("markdown.item", n=i + 1) for i in range(len(wedges))]
    values = [(w.theta2 - w.theta1) / 360 * 100 for w in wedges]
    return PieData(tuple(labels), tuple(values))


def _lines(ax: Any, lines: list[Any], t: Translator, max_points: int) -> LineData:
    n = len(lines[0].get_xdata())
    lines = [ln for ln in lines if len(ln.get_xdata()) == n]
    keep = squeeze(lines[0].get_ydata(), max_points)
    x = _readable_x(np.asarray(lines[0].get_xdata())[keep])
    series = []
    for k, ln in enumerate(lines):
        name = ln.get_label()
        name = (
            name
            if name and not name.startswith("_")
            else (ax.get_ylabel() or t("markdown.series", n=k + 1))
        )
        series.append(
            (name, tuple(float(v) for v in np.asarray(ln.get_ydata(), dtype=float)[keep]))
        )
    dates = np.asarray(lines[0].get_xdata()).dtype.kind in "MO"
    x_label = ax.get_xlabel() or (t("markdown.date") if dates else "")
    return LineData(tuple(x), tuple(series), x_label, ax.get_ylabel())


def _matrix(ax: Any) -> MatrixData | None:
    xl = [x.get_text() for x in ax.get_xticklabels()]
    yl = [x.get_text() for x in ax.get_yticklabels()]
    if not any(xl) or not any(yl):
        return None
    grid = [[""] * len(xl) for _ in yl]
    for text in ax.texts:
        x, y = text.get_position()
        i, j = round(y), round(x)
        if 0 <= i < len(yl) and 0 <= j < len(xl):
            grid[i][j] = text.get_text()
    return MatrixData(("", *xl), tuple((yl[i], *grid[i]) for i in range(len(yl))))
