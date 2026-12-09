"""Every chart builds a figure from the reference run, and the Markdown
renderer can read numbers back from each of them."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from portfolio_analyzer.lookthrough.overlap import pairwise_overlap, venn_geometry
from portfolio_analyzer.report import charts
from portfolio_analyzer.report.i18n import Translator
from portfolio_analyzer.report.model import Chart
from portfolio_analyzer.report.renderers.chart_data import extract
from tests.test_pipeline import analysis, scenario  # noqa: F401  (module fixtures)


def drawn(chart: Chart) -> Figure:
    fig = chart.draw()
    assert isinstance(fig, Figure)
    fig.draw_without_rendering()
    fig.savefig(io.BytesIO(), format="png", dpi=40)  # it can be rasterised
    return fig


def titles(fig: Figure) -> str:
    return " ".join(ax.get_title() for ax in fig.axes)


@pytest.mark.parametrize("language", ["en", "it"])
def test_every_chart_of_the_reference_run(analysis: Any, language: str) -> None:  # noqa: F811
    t = Translator(language)
    a = analysis
    built: list[Chart] = [
        charts.fund_pie(a.values, t),
        charts.currency_bars(a.currency_exposure, a.total_value, t),
        charts.factor_bars(a.factor_beta, t),
        charts.risk_contributions(
            a.risk_decomposition["Ticker"],
            a.risk_decomposition["Weight"],
            a.risk_decomposition["Risk_share"],
            a.portfolio_vol,
            t,
        ),
        charts.underwater(a.portfolio_value, "funds", t),
        charts.efficient_frontier(
            a.frontier.mu,
            a.frontier.cov,
            (a.frontier.current[0], a.frontier.current[1]),
            a.frontier.points,
            0.02,
            t,
            n_portfolios=500,
            seed=1,
            period="2021 -> 2026",
        ),
    ]
    for name, trajectories in a.monte_carlo.trajectories.items():
        built.append(
            charts.montecarlo_fan(trajectories, a.total_value, name, 10, 12, t, key=f"mc-{name}")
        )
    assert len(built) > 6
    keys = [c.key for c in built]
    assert len(set(keys)) == len(keys)
    for chart in built:
        fig = drawn(chart)
        assert chart.title
        assert extract(fig, t), chart.key
    # translated titles reach the figure
    mc = drawn(built[-1])
    assert ("Monte Carlo" in titles(mc)) and (("anni" in titles(mc)) == (language == "it"))


def two_funds() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = pd.DataFrame(
        {
            "fund": ["AAA.DE"] * 3 + ["BBB.DE"] * 3 + ["CCC.DE"] * 2,
            "key": ["x", "y", "z", "x", "y", "w", "z", "w"],
            "value_eur": [50.0, 30.0, 20.0, 40.0, 10.0, 10.0, 25.0, 25.0],
            "residual": [False] * 8,
        }
    )
    pairs, _ = pairwise_overlap(rows)
    return pairs, venn_geometry(pairs)


def test_overlap_matrix_and_venn_pages() -> None:
    t = Translator("en")
    pairs, geometry = two_funds()
    matrix = drawn(charts.overlap_matrix(pairs, t))
    labels = [x.get_text() for x in matrix.axes[0].get_xticklabels()]
    assert labels == ["AAA", "BBB", "CCC"]

    colours = charts.fund_colours({"AAA.DE": 100.0, "BBB.DE": 60.0, "CCC.DE": 50.0})
    pages = charts.venn_pages(pairs, geometry, colours, t, per_page=2, partial={"BBB.DE"})
    assert [p.key for p in pages] == ["venn-1", "venn-2"]
    assert pages[0].title.endswith("(1/2)")
    first = drawn(pages[0])
    assert "AAA ∩ BBB" in titles(first)
    assert "[partial data]" in titles(first)
    drawn(pages[1])


def test_top_companies_and_breakdown_bars() -> None:
    t = Translator("it")
    companies = pd.DataFrame(
        {
            "company": ["Alpha", "Beta", "Gamma"],
            "country": ["United States", "Japan", "Atlantis"],
            "sector": ["x", "y", "z"],
            "value": [300.0, 200.0, 100.0],
            "funds": ["A", "A", "B"],
        }
    )
    fig = drawn(charts.top_companies(companies, 1000.0, 2, {"Alpha"}, "G7", t))
    labels = [x.get_text() for x in fig.axes[0].get_yticklabels()]
    assert labels == ["Beta (JPN)", "Alpha (USA)"]
    assert "G7" in titles(fig)

    shares = pd.Series({f"c{i}": 10.0 - i for i in range(8)})
    chart = charts.breakdown_bars(shares, 3, "Paesi", "%", t, key="countries")
    names = [x.get_text() for x in drawn(chart).axes[0].get_yticklabels()]
    assert names[0] == "Altri" and len(names) == 4


def test_a_fan_starts_at_the_initial_capital() -> None:
    t = Translator("en")
    steps = np.cumsum(np.ones((50, 12)), axis=1) * 10 + 100
    fig = drawn(charts.montecarlo_fan(steps, 100.0, "gbm", 1, 12, t, key="mc"))
    median = next(ln for ln in fig.axes[0].lines if ln.get_color() == "navy")
    assert median.get_ydata()[0] == pytest.approx(100.0)
    assert len(median.get_ydata()) == 13


def test_report_pdf_embeds_the_charts(analysis: Any, tmp_path: Path) -> None:  # noqa: F811
    from datetime import date

    from pypdf import PdfReader

    from portfolio_analyzer.report.model import Document, Section
    from portfolio_analyzer.report.renderers.pdf import PdfRenderer

    t = Translator("en")
    chart = charts.fund_pie(analysis.values, t)
    doc = Document("T", date(2026, 1, 1), "en", "d", (Section("s", "S", (chart,)),))
    PdfRenderer(tmp_path / "r.pdf", t).render(doc)
    assert len(PdfReader(tmp_path / "r.pdf").pages[2].images) == 1
