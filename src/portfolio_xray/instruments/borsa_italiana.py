"""Terms of listed bonds, from the public pages of Borsa Italiana.

Bonds on the MOT market have everything on their main page, which the site
reaches from the ISIN alone. EuroTLX bonds are not reached that way: their
"full data" page has maturity and coupon frequency and is asked for directly.

This is best effort: an unlisted bond, a page that changed or a network error
all give ``None``, and the caller falls back to OpenFIGI. A site that cannot be
reached is not asked again, so a run does not wait for one timeout per bond.
Terms are cached in a JSON file for a few days, because a variable rate does
move.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

from portfolio_xray.instruments.bonds import ListedBond
from portfolio_xray.json_store import read_entries, write_entries
from portfolio_xray.prices.http import http_get

__all__ = ["EUROTLX_URL", "MOT_URL", "BorsaItaliana", "parse_page"]

_SITE = "https://www.borsaitaliana.it/borsa"
MOT_URL = _SITE + "/search/scheda.html?code={isin}&lang=en"
EUROTLX_URL = _SITE + "/obbligazioni/eurotlx/dati-completi.html?isin={isin}&mic=ETLX&lang=en"

# comments go first: the pages hold old conditional ones that wrap other tags
_HIDDEN = re.compile(r"<!--.*?-->|<(script|style)\b.*?</\1>", re.S | re.I)
_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
_CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")

_FREQUENCIES = {"annually": 1, "semiannually": 2, "quarterly": 4, "monthly": 12}
_MONTHS_APART = re.compile(r"^(\d+)\s+months?$")

# words Borsa Italiana puts in a bond's short name
_ZERO = re.compile(r"\bZC\b|(?<![\d.,])0%", re.I)
_FIXED = re.compile(r"\bTF\b", re.I)
_VARIABLE = re.compile(r"\b(TV|FR|FRN)\b|EURIBOR|EUR\d+M", re.I)
_STEPS = re.compile(r"\bSC\b|\bSTEP", re.I)
_INFLATION = re.compile(r"\bBTPI\b|\bBTP ITALIA\b|\bINFL", re.I)

_MAX_COUPON = 30.0


def _rows(page: str) -> dict[str, str]:
    """``label: value`` of every two-cell table row."""
    out: dict[str, str] = {}
    for row in _ROW.findall(_HIDDEN.sub(" ", page)):
        cells = [" ".join(html.unescape(_TAG.sub(" ", c)).split()) for c in _CELL.findall(row)]
        if len(cells) == 2 and cells[1]:
            out.setdefault(cells[0].lower(), cells[1])
    return out


def _date(text: str, fmt: str) -> date | None:
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        return None


def _maturity(rows: dict[str, str], today: date) -> date | None:
    if found := _date(rows.get("maturity", ""), "%m/%d/%Y"):
        return found
    parts = rows.get("expiry date", "").split("/")  # yy/mm/dd
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    year = 2000 + int(parts[0])
    if year < today.year - 1:  # two digits drop the century: 17 is 2117
        year += 100
    try:
        return date(year, int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def _accrual_start(rows: dict[str, str], today: date) -> date | None:
    found = _date(rows.get("interest commencement date", ""), "%y/%m/%d")
    if found is not None and found.year > today.year + 1:
        found = found.replace(year=found.year - 100)
    return found


def _rate(rows: dict[str, str], label: str) -> float | None:
    try:
        return float(rows.get(label, "").rstrip("%"))
    except ValueError:
        return None


def _frequency(text: str) -> int | None:
    text = text.strip().lower()
    if text in _FREQUENCIES:
        return _FREQUENCIES[text]
    if (found := _MONTHS_APART.match(text)) and int(found[1]) in (1, 3, 6, 12):
        return 12 // int(found[1])
    return None


def parse_page(page: str, isin: str, today: date) -> ListedBond | None:
    """The terms on a bond's page, or ``None`` if it is not that bond or they
    are not all there."""
    rows = _rows(page)
    if (rows.get("isin code") or rows.get("isin")) != isin:
        return None
    maturity = _maturity(rows, today)
    if maturity is None:
        return None
    name = rows.get("denomination") or rows.get("name") or rows.get("description") or ""
    frequency = _frequency(rows.get("coupon frequency", ""))
    coupon = _rate(rows, "annual coupon rate")
    if coupon is None and frequency is not None:
        periodic = _rate(rows, "periodic coupon rate")
        coupon = None if periodic is None else round(periodic * frequency, 6)
    if _ZERO.search(name) and not coupon:
        coupon, frequency = 0.0, None
    elif coupon is None or frequency is None or not 0 < coupon <= _MAX_COUPON:
        return None

    structure = rows.get("bond structure", "").lower()
    inflation = structure == "inflation linked" or bool(_INFLATION.search(name))
    variable = not _FIXED.search(name) and bool(
        _VARIABLE.search(name) or "euribor" in rows.get("payout description", "").lower()
    )
    changing = structure not in ("", "plain vanilla", "inflation linked") or bool(
        _STEPS.search(name)
    )
    return ListedBond(
        maturity=maturity,
        coupon_pct=coupon,
        coupon_freq=frequency,
        accrual_start=_accrual_start(rows, today),
        variable=variable,
        inflation=inflation,
        changing=changing,
    )


class BorsaItaliana:
    """``isin`` to :class:`ListedBond`, with a file cache in front of the site.

    Only what was found is remembered: an empty answer may be a passing error.
    After a connection error or a timeout the instance answers from the cache
    alone.
    """

    def __init__(
        self,
        cache_file: Path,
        ttl_days: int,
        get: Callable[[str], requests.Response] = http_get,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.cache_file = cache_file
        self.ttl = timedelta(days=ttl_days)
        self.get = get
        self.now = now
        self.unreachable = False

    def __call__(self, isin: str) -> ListedBond | None:
        entries = read_entries(self.cache_file)
        cached = self._fresh(entries.get(isin))
        if cached is not None:
            return cached
        terms = self._fetch(isin)
        if terms is not None:
            stored = {
                key: value.isoformat() if isinstance(value, date) else value
                for key, value in asdict(terms).items()
            }
            entries[isin] = {"stored_at": self.now().isoformat(), "terms": stored}
            write_entries(self.cache_file, entries)
        return terms

    def _fetch(self, isin: str) -> ListedBond | None:
        for url in (MOT_URL, EUROTLX_URL):
            if self.unreachable:
                break
            try:
                page = self.get(url.format(isin=isin)).text
            except (requests.ConnectionError, requests.Timeout):
                self.unreachable = True
                continue
            except (requests.RequestException, ValueError):
                continue
            terms = parse_page(page, isin, self.now().date())
            if terms is not None:
                return terms
        return None

    def _fresh(self, entry: dict[str, object] | None) -> ListedBond | None:
        if entry is None:
            return None
        try:
            if self.now() - datetime.fromisoformat(str(entry["stored_at"])) > self.ttl:
                return None
            raw = entry["terms"]
            assert isinstance(raw, dict)
            values = dict(raw)
            values["maturity"] = date.fromisoformat(values["maturity"])
            if values.get("accrual_start") is not None:
                values["accrual_start"] = date.fromisoformat(values["accrual_start"])
            return ListedBond(**values)
        except (KeyError, ValueError, TypeError, AssertionError):
            return None
