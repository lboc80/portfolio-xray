"""Modified duration and a linear rate-shock approximation.

Ports the legacy ``calcola_duration`` (modified duration from the cash-flow
schedule, discounted at the bond's own YTM) and ``_st_perdita_bond`` (the
stress-test linear approximation ``-duration * dy``, convexity ignored).
"""

from __future__ import annotations

from datetime import date

from portfolio_analyzer.config.models import BondConfig
from portfolio_analyzer.fixed_income.cashflows import cash_flows
from portfolio_analyzer.fixed_income.ytm import yield_to_maturity

__all__ = ["modified_duration", "price_change_for_shock"]

_DAYS_PER_YEAR = 365.25


def modified_duration(bond: BondConfig, market_value: float, as_of: date) -> float:
    """Modified duration computed from the cash-flow schedule (legacy
    ``calcola_duration``)."""
    flows, _accrued = cash_flows(bond, as_of)
    if not flows:
        return 0.0
    y = yield_to_maturity(bond, market_value, as_of)
    pv_total = 0.0
    pv_t = 0.0
    for d, c in flows:
        t = (d - as_of).days / _DAYS_PER_YEAR
        pv = c / (1 + y) ** t
        pv_total += pv
        pv_t += t * pv
    return (pv_t / pv_total) / (1 + y) if pv_total > 0 else 0.0


def price_change_for_shock(duration: float, shock_bps: float) -> float:
    """Linear price change for a parallel rate shock of ``shock_bps`` basis
    points, convexity ignored (legacy ``_st_perdita_bond``)."""
    return -duration * (shock_bps / 10000.0)
