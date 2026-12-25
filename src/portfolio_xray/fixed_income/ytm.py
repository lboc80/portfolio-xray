"""Yield to maturity by bisection on the dirty price.

Generic bisection on a cash-flow list, applied to the dirty price (clean
market value + accrued interest), rounded to 6 decimals -- the rounding is
relied upon downstream.
"""

from __future__ import annotations

from datetime import date

from portfolio_xray.config.models import BondConfig
from portfolio_xray.fixed_income.cashflows import cash_flows

__all__ = ["solve_ytm", "yield_to_maturity"]

_LO, _HI = -0.5, 1.0
_ITERATIONS = 200
_LO_LIMIT, _HI_LIMIT = -0.9999, 1000.0
_DAYS_PER_YEAR = 365.25


def solve_ytm(price: float, flows: list[tuple[date, float]], as_of: date) -> float:
    """Annualised compound yield solving ``price == sum(npv(flows))`` by
    bisection, on ``[-0.5, 1.0]`` unless the yield lies outside it.

    The bracket is widened until the net present value changes sign, so a
    yield outside the usual range is found rather than reported as the
    bound. Raises ``ValueError`` when no yield prices the flows.
    """

    def npv(r: float) -> float:
        s = -price
        for d, c in flows:
            t = (d - as_of).days / _DAYS_PER_YEAR
            s += c / (1 + r) ** t
        return s

    lo, hi = _LO, _HI
    while npv(hi) > 0 and hi < _HI_LIMIT:  # yield above the bracket
        lo, hi = hi, hi * 4
    while npv(lo) < 0 and lo > _LO_LIMIT:  # yield below the bracket
        lo, hi = -1 + (1 + lo) / 4, lo
    if npv(lo) < 0 or npv(hi) > 0:
        raise ValueError(f"no yield between {lo:.2%} and {hi:.2%} prices these cash flows")
    for _ in range(_ITERATIONS):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def yield_to_maturity(bond: BondConfig, market_value: float, as_of: date) -> float:
    """Annual compound YTM on the dirty price: the clean market value plus
    accrued interest.

    ``market_value`` is the broker's current market value of the position, a
    clean price -- not ``bond.nominal``.
    """
    if (bond.maturity - as_of).days <= 0:
        return 0.0
    flows, accrued = cash_flows(bond, as_of)
    return round(solve_ytm(market_value + accrued, flows, as_of), 6)
