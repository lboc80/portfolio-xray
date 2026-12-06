"""Xtrackers (DWS): the Excel behind the "Download" button.

The export exists per locale (the column names follow it); a locale that
fails is skipped and the next is tried. The parser recognises all of them.
"""

from __future__ import annotations

from portfolio_analyzer.config.models import XtrackersSource
from portfolio_analyzer.lookthrough.base import Fetched, HttpGet, SourceError
from portfolio_analyzer.lookthrough.parse import parse_holdings_table, read_raw_table
from portfolio_analyzer.prices.http import http_get

__all__ = ["LOCALES", "fetch"]

LOCALES = ("ITA/ITA", "GBR/ENG", "DEU/DEU")


def fetch(source: XtrackersSource, get: HttpGet = http_get) -> Fetched:
    """Download and parse the constituents of ``source``; the file carries no
    date, so ``as_of`` is ``None``."""
    errors: list[str] = []
    for locale in LOCALES:
        url = (
            f"https://etf.dws.com/etfdata/export/{locale}/excel/product/constituent/{source.isin}/"
        )
        try:
            response = get(url)
            table = parse_holdings_table(read_raw_table(response.content, "h.xlsx"))
            return Fetched(table, None)
        except Exception as exc:
            errors.append(f"{locale}: {exc}")
    raise SourceError("; ".join(errors))
