"""The allocation and risk sections, built from the reference run."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfReader

from portfolio_analyzer.config import AppConfig
from portfolio_analyzer.report import sections
from portfolio_analyzer.report.i18n import Translator
from portfolio_analyzer.report.model import Callout, Chart, Document, Section, Table
from portfolio_analyzer.report.renderers.markdown import MarkdownOptions, MarkdownRenderer
from portfolio_analyzer.report.renderers.pdf import PdfRenderer
from tests.test_pipeline import analysis, scenario  # noqa: F401  (module fixtures)

BUILDERS = {
    "black-litterman": sections.black_litterman,
    "frontier": sections.efficient_frontier,
    "risk": sections.risk,
    "stress": sections.stress,
    "monte-carlo": sections.monte_carlo,
}


def build(result: Any, config: AppConfig, language: str) -> list[Section]:
    t = Translator(language)
    return [fn(result, config, t) for fn in BUILDERS.values()]


def tables(section: Section) -> dict[str, Table]:
    return {b.title or "": b for b in section.blocks if isinstance(b, Table)}


@pytest.mark.parametrize("language", ["en", "it"])
def test_every_section_builds_with_a_title_and_a_summary(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
    language: str,
) -> None:
    built = build(analysis, example_config, language)
    assert [s.key for s in built] == list(BUILDERS)
    for section in built:
        assert section.title and section.summary
        assert any(isinstance(b, Table) for b in section.blocks)


def test_allocation_totals_and_values(analysis: Any, example_config: AppConfig) -> None:  # noqa: F811
    bl = sections.black_litterman(analysis, example_config, Translator("en"))
    allocation = tables(bl)["Allocation: current vs optimised"]
    assert [c.label for c in allocation.columns] == [
        "Ticker",
        "Current",
        "Mean-Variance",
        "Black-Litterman",
    ]
    assert len(allocation.rows) == len(analysis.tickers) + 1
    assert allocation.rows[-1].total and allocation.rows[-1].cells[1] == "100.0%"
    held = {r.cells[0]: r.cells[1] for r in allocation.rows[:-1]}
    assert set(held) == set(analysis.tickers)


def test_risk_flags_the_amplifiers(analysis: Any, example_config: AppConfig) -> None:  # noqa: F811
    risk = sections.risk(analysis, example_config, Translator("en"))
    contributions = tables(risk)["Contribution of each position to volatility"]
    flagged = [
        contributions.rows[i].cells[0] for i, r in enumerate(contributions.rows) if r.highlight
    ]
    assert flagged == ["QDVE.DE", "IUSN.DE"]
    assert sum(isinstance(b, Chart) for b in risk.blocks) == 2


def test_stress_is_sorted_by_loss_and_has_the_replay(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
) -> None:
    stress = sections.stress(analysis, example_config, Translator("en"))
    results = tables(stress)["Scenario results"]
    losses = [float(r.cells[2].rstrip("%")) for r in results.rows]
    assert losses == sorted(losses)
    assert "2008" in results.rows[0].cells[0]
    assert "Fund returns in the historical scenarios" in tables(stress)


def test_monte_carlo_has_one_row_and_one_chart_per_method(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
) -> None:
    mc = sections.monte_carlo(analysis, example_config, Translator("it"))
    results = next(iter(tables(mc).values()))
    assert [r.cells[0] for r in results.rows] == [
        "GBM (aggregato)",
        "Bootstrap a blocchi",
        "Multivariato",
    ]
    assert [b.key for b in mc.blocks if isinstance(b, Chart)] == [
        "monte-carlo-gbm",
        "monte-carlo-bootstrap",
        "monte-carlo-multivariate",
    ]


def test_the_sections_render_to_pdf_and_markdown(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
    tmp_path: Path,
) -> None:
    t = Translator("en")
    doc = Document(
        "Portfolio analysis",
        date(2026, 1, 1),
        "en",
        "Not advice.",
        tuple(build(analysis, example_config, "en")),
    )
    PdfRenderer(tmp_path / "r.pdf", t).render(doc)
    reader = PdfReader(tmp_path / "r.pdf")
    text = "\n".join(p.extract_text() for p in reader.pages)
    assert "Risk decomposition" in text and "Stress test" in text
    MarkdownRenderer(tmp_path / "r.md", t, MarkdownOptions(png=False)).render(doc)
    md = (tmp_path / "r.md").read_text()
    assert "## 3. Risk decomposition" in md
    assert "| Ticker |" in md


def test_diagnostics_become_callouts(analysis: Any, example_config: AppConfig) -> None:  # noqa: F811
    bl = sections.black_litterman(analysis, example_config, Translator("en"))
    callouts = [b for b in bl.blocks if isinstance(b, Callout)]
    assert any("inert" in c.text for c in callouts)
