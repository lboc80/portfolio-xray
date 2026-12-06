"""Coupon schedule and accrued interest for a bond position.

Ports the legacy ``_add_mesi`` (month arithmetic) and ``_flussi_bond`` (future
cash flows plus accrued interest, generated backwards from maturity so the
bond's exact issue date is never needed). The maths is unchanged; only the
bond dict becomes :class:`~portfolio_analyzer.config.models.BondConfig` and the
implicit ``date.today()`` becomes an explicit ``as_of``.
"""

from __future__ import annotations

from datetime import date

from portfolio_analyzer.config.models import BondConfig

__all__ = ["add_months", "cash_flows"]

_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

_NO_ACCRUAL_START = date(1900, 1, 1)


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def add_months(d: date, months: int) -> date:
    """Add ``months`` (may be negative) to ``d``, clamping the day to the
    length of the target month (legacy ``_add_mesi``)."""
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    days_in_month = 29 if (m == 2 and _is_leap(y)) else _DAYS_IN_MONTH[m - 1]
    return date(y, m, min(d.day, days_in_month))


def cash_flows(bond: BondConfig, as_of: date) -> tuple[list[tuple[date, float]], float]:
    """Future cash flows ``[(date, amount)]`` on the nominal held, plus the
    accrued interest as of ``as_of`` (legacy ``_flussi_bond``).

    Handles zero-coupon, fixed-coupon and step-up bonds. Coupon dates are
    generated backwards from maturity: this is the legacy's way of avoiding
    the need to know the bond's exact issue date.
    """
    nominal = bond.nominal
    if bond.maturity <= as_of:
        return [], 0.0
    if bond.kind == "zero_coupon" or (not bond.step_up and bond.coupon_pct == 0):
        return [(bond.maturity, nominal)], 0.0

    freq = bond.effective_coupon_freq
    step = 12 // freq

    def rate(d: date) -> float:
        if bond.step_up:
            return next(
                (t.rate for t in bond.step_up if t.start < d <= t.end),
                bond.step_up[-1].rate,
            )
        return bond.coupon_pct / 100.0

    accrual_start = bond.accrual_start or _NO_ACCRUAL_START
    coupon_dates = [bond.maturity]
    k = 1
    while True:
        d = add_months(bond.maturity, -step * k)
        if d <= accrual_start or d < add_months(as_of, -step):
            coupon_dates.append(max(d, accrual_start) if accrual_start.year > 1900 else d)
            break
        coupon_dates.append(d)
        k += 1
    sorted_coupon_dates = sorted(set(coupon_dates))

    flows: list[tuple[date, float]] = []
    for d in sorted_coupon_dates:
        if d <= as_of:
            continue
        c = nominal * rate(d) / freq
        if d == bond.maturity:
            c += nominal + nominal * bond.final_premium_pct / 100.0
        flows.append((d, c))

    prec = max((d for d in sorted_coupon_dates if d <= as_of), default=None)
    succ = min((d for d, _ in flows), default=None)
    accrued = 0.0
    if prec is not None and succ is not None and succ > prec:
        accrued = nominal * rate(succ) / freq * (as_of - prec).days / (succ - prec).days
    return flows, accrued
