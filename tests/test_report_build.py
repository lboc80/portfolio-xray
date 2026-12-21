"""The whole report: remaining sections, selection, and the end-to-end documents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfReader

from portfolio_xray.config import AppConfig
from portfolio_xray.report import sections
from portfolio_xray.report.build import SECTIONS, build_document, select_sections
from portfolio_xray.report.i18n import Translator
from portfolio_xray.report.model import Bullets, Chart, Preformatted, Table
from portfolio_xray.report.renderers.markdown import MarkdownOptions, MarkdownRenderer
from portfolio_xray.report.renderers.pdf import PdfRenderer
from tests.test_pipeline import analysis, scenario  # noqa: F401  (module fixtures)


def with_report(config: AppConfig, **update: Any) -> AppConfig:
    return config.model_copy(update={"report": config.report.model_copy(update=update)})


def test_selection_by_name_and_number_keeps_the_conclusions() -> None:
    keys = list(SECTIONS)
    assert select_sections(None) == keys
    assert select_sections(["7", "risk"]) == ["risk", "concentration", "conclusions"]
    assert select_sections(["1"]) == ["black-litterman", "conclusions"]
    with pytest.raises(ValueError, match="unknown section"):
        select_sections(["nonsense"])
    with pytest.raises(ValueError, match="unknown section"):
        select_sections(["10"])


def test_currency_and_factors(analysis: Any, example_config: AppConfig) -> None:  # noqa: F811
    t = Translator("en")
    cur = sections.currency(analysis, example_config, t)
    table = next(b for b in cur.blocks if isinstance(b, Table))
    assert table.rows[-1].total
    assert any(isinstance(b, Chart) for b in cur.blocks)
    fac = sections.factors(analysis, example_config, t)
    betas = next(b for b in fac.blocks if isinstance(b, Table))
    assert len(betas.rows) == len(analysis.factor_beta)


def test_concentration_covers_companies_countries_and_overlaps(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
) -> None:
    section = sections.concentration(analysis, example_config, Translator("en"))
    keys = [b.key for b in section.blocks if isinstance(b, Chart)]
    assert "fund-pie" in keys and "top-companies" in keys
    assert "breakdown-countries" in keys and "breakdown-sectors" in keys
    assert "overlap-matrix" in keys and any(k.startswith("venn") for k in keys)


def test_concentration_without_a_look_through_says_so(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
) -> None:
    import dataclasses

    bare = dataclasses.replace(analysis, lookthrough=None)
    section = sections.concentration(bare, example_config, Translator("en"))
    assert any("not available" in getattr(b, "text", "") for b in section.blocks)


@pytest.mark.parametrize("language", ["en", "it"])
def test_conclusions_hold_the_dashboard_and_the_findings(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
    language: str,
) -> None:
    section = sections.conclusions(analysis, example_config, Translator(language))
    dashboard = next(b for b in section.blocks if isinstance(b, Preformatted))
    assert "%" in dashboard.text
    bullets = [b for b in section.blocks if isinstance(b, Bullets)]
    assert len(bullets) == 3 and all(b.items for b in bullets)


def test_the_document_renders_to_pdf_and_markdown(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
    tmp_path: Path,
) -> None:
    config = with_report(example_config, language="it", title="Analisi di prova")
    document = build_document(analysis, config)
    assert [s.key for s in document.sections] == list(SECTIONS)
    assert document.title == "Analisi di prova" and document.language == "it"
    assert any("EUR" in f for f in document.facts)
    assert document.subtitle == "Example portfolio"  # the label of the portfolio file

    pdf = tmp_path / "report.pdf"
    PdfRenderer(pdf, Translator("it")).render(document)
    reader = PdfReader(pdf)
    assert len(reader.pages) > 20
    assert "Conclusioni" in reader.pages[0].extract_text()

    md = tmp_path / "report.md"
    MarkdownRenderer(md, Translator("it"), MarkdownOptions(png=False)).render(document)
    assert "Conclusioni" in md.read_text(encoding="utf-8")


def test_a_chosen_subset_builds_only_those_sections(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
) -> None:
    config = with_report(example_config, sections=["currency", "6"])
    document = build_document(analysis, config)
    assert [s.key for s in document.sections] == ["currency", "factors", "conclusions"]
