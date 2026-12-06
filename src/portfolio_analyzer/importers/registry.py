"""Importer selection: explicit from the configuration or by sniffing."""

from __future__ import annotations

from pathlib import Path

from portfolio_analyzer.config.models import AppConfig
from portfolio_analyzer.importers.base import ExportParseError, Importer
from portfolio_analyzer.importers.directa import DirectaImporter
from portfolio_analyzer.importers.generic_csv import GenericCsvImporter
from portfolio_analyzer.portfolio.schema import Portfolio

__all__ = ["available_importers", "load_portfolio", "select_importer"]


def available_importers(config: AppConfig) -> list[Importer]:
    importers: list[Importer] = [DirectaImporter()]
    if config.portfolio.generic_csv is not None:
        importers.append(GenericCsvImporter(config.portfolio.generic_csv))
    return importers


def select_importer(text: str, config: AppConfig) -> Importer:
    """The importer named in ``portfolio.importer``, or the first one whose
    ``sniff`` accepts the text when it is ``auto``."""
    choice = config.portfolio.importer
    importers = available_importers(config)
    if choice != "auto":
        for imp in importers:
            if imp.name == choice:
                return imp
        raise ExportParseError(
            f"importer {choice!r} is not available"
            + (" (portfolio.generic_csv mapping missing)" if choice == "generic_csv" else "")
        )
    for imp in importers:
        if imp.sniff(text):
            return imp
    raise ExportParseError("no importer recognises this file (set portfolio.importer)")


def load_portfolio(path: str | Path, config: AppConfig) -> Portfolio:
    """Read an export with the right importer (positions still unclassified)."""
    p = Path(path)
    encoding = "utf-8-sig"
    if config.portfolio.importer == "generic_csv" and config.portfolio.generic_csv is not None:
        encoding = config.portfolio.generic_csv.encoding
    try:
        text = p.read_text(encoding=encoding)
    except UnicodeDecodeError as e:
        raise ExportParseError(f"{p}: cannot decode as {encoding}: {e}") from e
    return select_importer(text, config).parse(text)
