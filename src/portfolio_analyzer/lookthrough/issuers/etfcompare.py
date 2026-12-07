"""etfcompare.eu: full holdings of most UCITS ETFs from a single call by ISIN.

``GET https://etfcompare.eu/api/fund?q=<ISIN>`` answers JSON with the fund's
facts (``fund``) and its holdings (``holdings``). The service has no published
terms or API documentation, so it is treated as an unstable third party: only
a public fund ISIN is ever sent, and any answer that does not look right is an
error that lets the next source in the chain take over.

``holdings.basis`` says whether the list is the fund's own (``reported``) or
another fund's on the same index (``index-proxy``, e.g. swap-based ETFs); the
latter is returned with the note ``proxy``. A list that covers only part of
the fund is returned with the note ``partial``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from portfolio_analyzer.config.models import EtfCompareSource
from portfolio_analyzer.lookthrough.base import (
    HOLDING_COLUMNS,
    Fetched,
    HoldingsTable,
    HttpGet,
    SourceError,
)
from portfolio_analyzer.lookthrough.normalize import canonical_country, canonical_sector
from portfolio_analyzer.prices.http import http_get

__all__ = [
    "MAX_TOTAL",
    "MIN_TOTAL",
    "FundFacts",
    "fetch",
    "fund_facts",
    "parse_facts",
    "parse_response",
    "url_for",
]

_URL = "https://etfcompare.eu/api/fund?q="
MIN_TOTAL = 50.0
"""A list whose weights sum to less than this (percent) is too thin to use."""
MAX_TOTAL = 105.0
"""... and more than this is not a holdings list of a single fund."""

_NON_EQUITY = ("BOND", "CASH", "FUTURE", "DERIV", "SWAP", "FX", "MM", "MONEY", "FIXED")


def url_for(isin: str) -> str:
    return f"{_URL}{isin}"


def _is_equity(asset_class: object) -> bool:
    text = str(asset_class or "").upper()
    return not any(token in text for token in _NON_EQUITY)


def parse_response(payload: Any, isin: str) -> Fetched:
    """The holdings in an API answer, or :class:`SourceError` with the reason."""
    if not isinstance(payload, dict) or not payload.get("found"):
        raise SourceError(f"{isin}: fund not found")
    block = payload.get("holdings")
    if not isinstance(block, dict) or not block.get("ok"):
        raise SourceError(f"{isin}: the fund is known but has no holdings")
    rows = block.get("holdings")
    if not isinstance(rows, list) or not rows:
        raise SourceError(f"{isin}: empty holdings list")

    records = []
    for row in rows:
        if not isinstance(row, dict) or not _is_equity(row.get("assetClass")):
            continue
        try:
            weight = float(row.get("weight") or 0)
        except (TypeError, ValueError):
            continue
        name = str(row.get("name") or "").strip()
        if weight > 0 and name:
            records.append(
                {
                    "name": name,
                    "isin": str(row.get("isin") or "").strip(),
                    "country": canonical_country(row.get("countryCode") or row.get("country")),
                    "sector": canonical_sector(row.get("gicsSector") or row.get("sector")),
                    "weight": weight,
                }
            )
    if not records:
        raise SourceError(f"{isin}: no equity row with positive weight")
    frame = pd.DataFrame.from_records(records, columns=list(HOLDING_COLUMNS))
    total = float(frame["weight"].sum())
    if not MIN_TOTAL <= total <= MAX_TOTAL:
        raise SourceError(f"{isin}: weights sum to {total:.1f}%, not a holdings list")
    frame["weight"] = frame["weight"] / total * 100.0

    note: str | None = None
    if block.get("basis") == "index-proxy":
        note = "proxy"
    elif block.get("coverage") not in (None, "full"):
        note = "partial"
    as_of = block.get("asOf")
    return Fetched(HoldingsTable(frame), str(as_of) if as_of else None, note)


def fetch(source: EtfCompareSource, isin: str, get: HttpGet = http_get) -> Fetched:
    """Download and parse the holdings of ``source.isin`` (or ``isin``)."""
    target = source.isin or isin
    response = get(url_for(target))
    try:
        payload = json.loads(response.content)
    except ValueError as exc:
        raise SourceError(f"{target}: not JSON (a bot or error page?)") from exc
    return parse_response(payload, target)


@dataclass(frozen=True)
class FundFacts:
    """What the service says about the fund itself (strings as published)."""

    name: str
    focus: str
    """Investment focus, e.g. ``Equity, World`` or ``Money Market, EUR``."""
    index: str
    inception_date: str


def parse_facts(payload: Any) -> FundFacts | None:
    """The fund facts in an API answer; ``None`` when the fund is unknown."""
    if not isinstance(payload, dict) or not payload.get("found"):
        return None
    fund = payload.get("fund")
    if not isinstance(fund, dict):
        return None
    return FundFacts(
        name=str(fund.get("name") or ""),
        focus=str(fund.get("investmentFocus") or ""),
        index=str(fund.get("index") or ""),
        inception_date=str(fund.get("inceptionDate") or ""),
    )


def fund_facts(isin: str, get: HttpGet = http_get) -> FundFacts | None:
    """Facts of the fund ``isin``; ``None`` when the service does not answer
    usefully (the facts are a hint, never a requirement)."""
    try:
        return parse_facts(json.loads(get(url_for(isin)).content))
    except Exception:
        return None
