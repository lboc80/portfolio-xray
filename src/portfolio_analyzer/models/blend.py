"""Equity sleeve + fixed-income blend, assuming zero equity-bond correlation.

Two legacy functions share this arithmetic: ``_bl_perf_totale`` (return, vol
and Sharpe of the whole portfolio, printed for both MV and BL) and
``_rd_effetto_bond`` (how much the bonds reduce the equity-only volatility,
in the risk-decomposition section). Both aggregate each bond's YTM/vol
value-weighted, then combine equity and fixed-income variances as
independent (declared assumption, not fitted): ``vol_tot = sqrt((share_eq *
vol_eq)^2 + (share_fi * vol_fi)^2)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BlendResult",
    "BondEffect",
    "FixedIncomePosition",
    "aggregate_fixed_income",
    "blend_with_fixed_income",
    "bond_effect",
]


@dataclass(frozen=True)
class FixedIncomePosition:
    """The three numbers the blend needs from one bond position."""

    value: float
    ytm: float
    vol: float


@dataclass(frozen=True)
class BlendResult:
    fixed_income_share: float
    fixed_income_return: float
    fixed_income_vol: float
    cash_share: float
    expected_return: float
    expected_vol: float
    sharpe: float


@dataclass(frozen=True)
class BondEffect:
    equity_share: float
    bond_share: float
    bond_vol: float
    equity_vol: float
    total_vol: float


def aggregate_fixed_income(positions: Sequence[FixedIncomePosition]) -> tuple[float, float, float]:
    """``(total_value, value_weighted_ytm, value_weighted_vol)``; zeros when empty."""
    total = sum(p.value for p in positions)
    if total <= 0:
        return 0.0, 0.0, 0.0
    ytm = sum(p.ytm * p.value for p in positions) / total
    vol = sum(p.vol * p.value for p in positions) / total
    return total, ytm, vol


def _blended_vol(share_a: float, vol_a: float, share_b: float, vol_b: float) -> float:
    return math.sqrt((share_a * vol_a) ** 2 + (share_b * vol_b) ** 2)


def blend_with_fixed_income(
    equity_return: float,
    equity_vol: float,
    equity_share: float,
    fixed_income: Sequence[FixedIncomePosition],
    total_value: float,
    risk_free_rate: float,
) -> BlendResult:
    """Whole-portfolio return/vol/Sharpe blending the equity sleeve with the
    fixed-income positions (legacy ``_bl_perf_totale``)."""
    fi_value, fi_return, fi_vol = aggregate_fixed_income(fixed_income)
    fi_share = fi_value / total_value if total_value > 0 else 0.0
    cash_share = max(0.0, 1.0 - equity_share - fi_share)
    total_return = equity_return * equity_share + fi_return * fi_share
    total_vol = _blended_vol(equity_share, equity_vol, fi_share, fi_vol)
    sharpe = (total_return - risk_free_rate) / total_vol if total_vol > 0 else 0.0
    return BlendResult(
        fixed_income_share=fi_share,
        fixed_income_return=fi_return,
        fixed_income_vol=fi_vol,
        cash_share=cash_share,
        expected_return=total_return,
        expected_vol=total_vol,
        sharpe=sharpe,
    )


def bond_effect(
    equity_vol: float,
    equity_share: float,
    fixed_income: Sequence[FixedIncomePosition],
    total_value: float,
) -> BondEffect:
    """How much the bonds dilute the equity-only volatility (legacy
    ``_rd_effetto_bond``)."""
    fi_value, _, fi_vol = aggregate_fixed_income(fixed_income)
    fi_share = fi_value / total_value if total_value > 0 else 0.0
    total_vol = _blended_vol(equity_share, equity_vol, fi_share, fi_vol)
    return BondEffect(
        equity_share=equity_share,
        bond_share=fi_share,
        bond_vol=fi_vol,
        equity_vol=equity_vol,
        total_vol=total_vol,
    )
