"""Assemble the report: choose the sections, run them, wrap them in a document."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from portfolio_xray.config.draft import left_out
from portfolio_xray.config.models import AppConfig
from portfolio_xray.report import sections
from portfolio_xray.report.i18n import Translator, translator_for
from portfolio_xray.report.model import Callout, Document, Section

if TYPE_CHECKING:
    from portfolio_xray.pipeline import PortfolioAnalysis

__all__ = ["SECTIONS", "build_document", "select_sections"]

SectionBuilder = Callable[["PortfolioAnalysis", AppConfig, Translator], Section]

SECTIONS: dict[str, SectionBuilder] = {
    "black-litterman": sections.black_litterman,
    "monte-carlo": sections.monte_carlo,
    "stress": sections.stress,
    "risk": sections.risk,
    "currency": sections.currency,
    "factors": sections.factors,
    "concentration": sections.concentration,
    "frontier": sections.efficient_frontier,
    "conclusions": sections.conclusions,
}
"""Every section in report order; the position (from 1) is its number."""

CONCLUSIONS = "conclusions"

_UP_FRONT = ("bounds_recomputed", "proxy_by_index", "proxy_by_focus")
"""Diagnostics said at the start of the report, after the lines left out."""


def select_sections(requested: Sequence[str] | None) -> list[str]:
    """The section keys to build, in report order.

    ``requested`` holds keys or 1-based numbers (``None`` or empty = all).
    The conclusions are always included: they read every metric, whatever
    sections are shown.
    """
    keys = list(SECTIONS)
    if not requested:
        return keys
    chosen: set[str] = {CONCLUSIONS}
    for item in requested:
        name = str(item).strip().lower()
        if name in SECTIONS:
            chosen.add(name)
        elif name.isdigit() and 1 <= int(name) <= len(keys):
            chosen.add(keys[int(name) - 1])
        else:
            raise ValueError(
                f"unknown section {item!r}; choose from {', '.join(keys)} or 1-{len(keys)}"
            )
    return [k for k in keys if k in chosen]


def build_document(
    analysis: PortfolioAnalysis,
    config: AppConfig,
    translator: Translator | None = None,
) -> Document:
    """The report of ``analysis`` as a format-neutral document."""
    t = translator or translator_for(config.report)
    built = tuple(
        SECTIONS[key](analysis, config, t) for key in select_sections(config.report.sections)
    )
    facts: tuple[str, ...] = (
        t("document.as_of", date=analysis.as_of.strftime("%d/%m/%Y")),
        t("document.value", value=f"{analysis.total_value:,.2f}"),
        t("document.positions", funds=len(analysis.tickers), bonds=len(analysis.bond_values)),
    )
    value = analysis.left_out_value
    if value:
        share = value / (analysis.total_value + value)
        facts += (t("document.left_out", value=f"{value:,.0f}", share=f"{share:.1%}"),)
    # Said up front, in whichever section comes first.
    notes = left_out(analysis.diagnostics)
    notes += [d for d in analysis.diagnostics if d.code in _UP_FRONT]
    if notes:
        callouts = tuple(Callout(t.diagnostic(d), "warning") for d in notes)
        built = (replace(built[0], blocks=callouts + built[0].blocks), *built[1:])
    return Document(
        title=config.report.title,
        subtitle=analysis.portfolio.label,
        as_of=analysis.as_of,
        language=t.language,
        disclaimer=t("disclaimer"),
        sections=built,
        facts=facts,
    )
