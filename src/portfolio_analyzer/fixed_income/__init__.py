"""Bond cash flows, yield to maturity and modified duration.

Pure functions taking an explicit ``as_of: date`` (§4.2 of ARCHITECTURE.md);
none of them read the clock. See ``ARCHITECTURE.md`` §3.5 for the legacy
symbol map.
"""

from __future__ import annotations

from portfolio_analyzer.fixed_income.cashflows import add_months, cash_flows
from portfolio_analyzer.fixed_income.duration import modified_duration, price_change_for_shock
from portfolio_analyzer.fixed_income.settlement import settlement_date, target_holidays
from portfolio_analyzer.fixed_income.ytm import solve_ytm, yield_to_maturity

__all__ = [
    "add_months",
    "cash_flows",
    "modified_duration",
    "price_change_for_shock",
    "settlement_date",
    "solve_ytm",
    "target_holidays",
    "yield_to_maturity",
]
