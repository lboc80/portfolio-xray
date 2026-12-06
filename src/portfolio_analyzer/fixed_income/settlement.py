"""Settlement date on the TARGET calendar (legacy ``_pasqua``, ``_festivi``
and ``data_regolamento_bond``).

MOT bond prices in the broker CSV settle T+2, so yield, accrued interest and
duration are computed at the settlement date, not at the CSV date.
"""

from __future__ import annotations

from datetime import date, timedelta

__all__ = ["easter", "settlement_date", "target_holidays"]

SETTLEMENT_LAG_DAYS = 2


def easter(year: int) -> date:
    """Western Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month, day = divmod(h + el - 7 * m + 114, 31)
    return date(year, month, day + 1)


def target_holidays(year: int, *, milan: bool = False) -> set[date]:
    """TARGET closing days: 1 Jan, Good Friday, Easter Monday, 1 May, 25 and
    26 Dec. With ``milan=True`` also 15 Aug, 24 Dec and 31 Dec (Borsa
    Italiana)."""
    e = easter(year)
    days = {
        date(year, 1, 1),
        date(year, 5, 1),
        date(year, 12, 25),
        date(year, 12, 26),
        e - timedelta(days=2),
        e + timedelta(days=1),
    }
    if milan:
        days |= {date(year, 8, 15), date(year, 12, 24), date(year, 12, 31)}
    return days


def settlement_date(as_of: date, lag: int = SETTLEMENT_LAG_DAYS) -> date:
    """``as_of`` plus ``lag`` TARGET business days (weekends and TARGET
    holidays skipped)."""
    d = as_of
    remaining = lag
    while remaining:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in target_holidays(d.year):
            remaining -= 1
    return d
