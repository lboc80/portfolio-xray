"""SPDR (State Street): the public daily Excel of the EMEA fund list."""

from __future__ import annotations

import re

from portfolio_analyzer.config.models import SsgaSource
from portfolio_analyzer.lookthrough.base import Fetched, HttpGet
from portfolio_analyzer.lookthrough.parse import parse_holdings_table, read_raw_table
from portfolio_analyzer.prices.http import http_get

__all__ = ["fetch"]

_AS_OF_RE = re.compile(r"as of[:\s]*([0-9]{1,2}[-/ ][A-Za-z]{3,}[-/ ][0-9]{4})", re.I)


def fetch(source: SsgaSource, get: HttpGet = http_get) -> Fetched:
    """Download and parse the holdings of ``source``; the date is read from
    the first rows of the sheet."""
    url = (
        "https://www.ssga.com/library-content/products/fund-data/etfs/emea/"
        f"holdings-daily-emea-en-{source.ticker.lower()}.xlsx"
    )
    raw = read_raw_table(get(url).content, "h.xlsx")
    as_of = None
    for cell in raw.head(6).to_numpy().ravel():
        match = _AS_OF_RE.search(str(cell))
        if match:
            as_of = match.group(1)
            break
    return Fetched(parse_holdings_table(raw), as_of)
