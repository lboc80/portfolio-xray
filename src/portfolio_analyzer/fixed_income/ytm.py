"""Yield to maturity by bisection on the dirty price.

Ports the legacy ``_ytm_da_flussi`` (generic bisection on a cash-flow list)
and ``calcola_rendimento_annuo`` (dirty price = clean market value + accrued,
rounded to 6 decimals -- the rounding is relied upon downstream, see NOTES.md).
"""

from __future__ import annotations

from datetime import date

from portfolio_analyzer.config.models import BondConfig
from portfolio_analyzer.fixed_income.cashflows import cash_flows

__all__ = ["solve_ytm", "yield_to_maturity"]

_LO, _HI = -0.5, 1.0
_ITERATIONS = 200
_DAYS_PER_YEAR = 365.25


def solve_ytm(price: float, flows: list[tuple[date, float]], as_of: date) -> float:
    """Annualised compound yield solving ``price == sum(npv(flows))`` by
    bisection on ``[-0.5, 1.0]`` (legacy ``_ytm_da_flussi``)."""

    def npv(r: float) -> float:
        s = -price
        for d, c in flows:
            t = (d - as_of).days / _DAYS_PER_YEAR
            s += c / (1 + r) ** t
        return s

    lo, hi = _LO, _HI
    for _ in range(_ITERATIONS):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def yield_to_maturity(bond: BondConfig, market_value: float, as_of: date) -> float:
    """Annual compound YTM on the dirty (tel quel) price: the clean market
    value plus accrued interest (legacy ``calcola_rendimento_annuo``).

    ``market_value`` is the broker's current market value of the position
    (the legacy's ``valore_attuale``), a clean price -- not ``bond.nominal``.
    """
    if (bond.maturity - as_of).days <= 0:
        return 0.0
    flows, accrued = cash_flows(bond, as_of)
    return round(solve_ytm(market_value + accrued, flows, as_of), 6)
