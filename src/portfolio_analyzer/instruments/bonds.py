"""Bond terms from OpenFIGI's description of a bond and the broker's line.

OpenFIGI names a bond by issuer, coupon and maturity, e.g.
``BTPS 3.25 06/13/27 VALR``; ``V5.375`` is a coupon that will reset, ``F`` a
floater and ``PERP`` a bond with no maturity. Coupon frequency, step-up
schedules and premiums are not in it: the frequency follows the market's
convention and the rest is reported as an approximation.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date

from portfolio_analyzer.config.models import BondConfig
from portfolio_analyzer.portfolio.schema import Position

__all__ = [
    "BondDescription",
    "BtpQuery",
    "btp_query",
    "has_bond_shape",
    "infer_bond",
    "parse_description",
]

_SHAPE = re.compile(r"\s(\d{2}/\d{2}/\d{2}|PERP)(\s|$)")
_DESCRIPTION = re.compile(
    r"^(?P<issuer>\S+)\s+(?P<variable>V?)(?P<coupon>\d+(?:\.\d+)?)\s+"
    r"(?P<month>\d{2})/(?P<day>\d{2})/(?P<year>\d{2})(?P<tags>(?:\s+\S+)*)$"
)
# month abbreviations Italian brokers print after a BTP, long and short forms
_MONTHS = {
    name: month
    for month, names in enumerate(
        (
            ("GEN", "GE"),
            ("FEB", "FB"),
            ("MAR", "MZ"),
            ("APR", "AP"),
            ("MAG", "MG"),
            ("GIU", "GN"),
            ("LUG", "LG"),
            ("AGO", "AG"),
            ("SET", "ST"),
            ("OTT", "OT"),
            ("NOV", "NV"),
            ("DIC", "DC"),
        ),
        start=1,
    )
    for name in names
}
_NAME_MATURITY = re.compile(rf"\b({'|'.join(_MONTHS)})(\d{{2}})\b")
# tags OpenFIGI appends to the special BTPs, by the word in the broker's name
_BTP_TAGS = {"VALORE": "VALR", "ITALIA": "ICPI"}
# retail BTPs whose OpenFIGI tag is unknown: a plain BTP must not stand in for them
_UNTAGGED = re.compile(r"\b(PIU|PIÙ|FUTURA)\b")
# issuers that pay twice a year; US ISINs do too, everything else once
_SEMIANNUAL_ISSUERS = {"BTPS", "CCTS", "T", "UKT"}
# a price per 100 of nominal outside this range is not quoted that way
_PRICE_RANGE = (20.0, 300.0)


@dataclass(frozen=True)
class BondDescription:
    issuer: str
    coupon_pct: float
    maturity: date
    variable: bool
    tags: frozenset[str]


@dataclass(frozen=True)
class BtpQuery:
    """How to look up a BTP whose code OpenFIGI does not list."""

    issuer: str
    first: date
    last: date
    tag: str | None

    def pick(self, descriptions: list[str], as_of: date) -> str | None:
        """The only description matching the query, or ``None`` if not exactly one."""
        special = set(_BTP_TAGS.values())
        matches = set()
        for text in descriptions:
            found = parse_description(text, as_of)
            if found is not None and found.tags & special == ({self.tag} if self.tag else set()):
                matches.add(text)
        return matches.pop() if len(matches) == 1 else None


def has_bond_shape(text: str) -> bool:
    """The description carries a maturity date (or says there is none)."""
    return _SHAPE.search(text) is not None


def parse_description(text: str, as_of: date) -> BondDescription | None:
    """Coupon and maturity, or ``None`` for floaters, perpetuals and unknown forms."""
    match = _DESCRIPTION.match(text.strip())
    if match is None:
        return None
    variable = bool(match["variable"])
    coupon = float(match["coupon"])
    if variable and coupon == 0:
        return None
    year = 2000 + int(match["year"])
    if year < as_of.year - 1:  # the description drops the century: 17 is 2117
        year += 100
    try:
        maturity = date(year, int(match["month"]), int(match["day"]))
    except ValueError:
        return None
    tags = frozenset(match["tags"].split())
    return BondDescription(match["issuer"], coupon, maturity, variable, tags)


def btp_query(name: str) -> BtpQuery | None:
    """Maturity month and kind from a name such as ``BTP VALORE SC MAR32``."""
    upper = name.upper()
    when = _NAME_MATURITY.search(upper)
    if when is None or re.search(r"\bBTP\b", upper) is None or _UNTAGGED.search(upper):
        return None
    month, year = _MONTHS[when[1]], 2000 + int(when[2])
    tag = next((tag for word, tag in _BTP_TAGS.items() if word in upper), None)
    last_day = calendar.monthrange(year, month)[1]
    return BtpQuery("BTPS", date(year, month, 1), date(year, month, last_day), tag)


def _nominal(position: Position) -> float | None:
    """Nominal held, in the portfolio currency."""
    low, high = _PRICE_RANGE
    if position.price is not None and low <= position.price <= high:
        return round(position.value * 100.0 / position.price, 2)
    # no price per 100: trust the quantity only if it is visibly a nominal
    ratio = position.implied_price
    if position.currency == "EUR" and ratio is not None and low <= ratio * 100 <= high:
        return position.quantity
    return None


def _frequency(isin: str, description: BondDescription) -> int:
    if "VALR" in description.tags:
        return 4
    return 2 if description.issuer in _SEMIANNUAL_ISSUERS or isin.startswith("US") else 1


def infer_bond(position: Position, description: BondDescription) -> BondConfig | None:
    """A bond entry for ``position``, or ``None`` when its nominal cannot be told."""
    nominal = _nominal(position)
    if nominal is None or nominal <= 0:
        return None
    zero = description.coupon_pct == 0
    return BondConfig(
        isin=position.isin,
        name=position.name,
        kind="zero_coupon" if zero else "fixed_coupon",
        nominal=nominal,
        maturity=description.maturity,
        coupon_pct=description.coupon_pct,
        coupon_freq=None if zero else _frequency(position.isin, description),
        currency=position.currency,
    )
