"""Portfolio optimisation models: expected returns, covariance, mean-variance,
Black-Litterman, the efficient frontier, and the equity/fixed-income blend.

``mean_variance`` and ``black_litterman`` each export an ``optimise``
function; both are kept reachable as submodules (``models.mean_variance
.optimise(...)``, ``models.black_litterman.optimise(...)``) rather than
flattened into this namespace, to avoid the name collision.
"""

from __future__ import annotations

from portfolio_analyzer.models import black_litterman, frontier, mean_variance
from portfolio_analyzer.models.black_litterman import (
    BlackLittermanResult,
    ResolvedView,
    ViewDiagnostic,
    build_view_matrices,
    prior_weights,
)
from portfolio_analyzer.models.blend import (
    BlendResult,
    BondEffect,
    FixedIncomePosition,
    aggregate_fixed_income,
    blend_with_fixed_income,
    bond_effect,
)
from portfolio_analyzer.models.covariance import ledoit_wolf
from portfolio_analyzer.models.expected_returns import shrunk_expected_returns
from portfolio_analyzer.models.frontier import (
    FrontierPoints,
    OptimalPoint,
    apply_scenario,
    max_feasible_return,
    optimal_points,
    parameters,
    portfolio_metrics,
    random_cloud,
)
from portfolio_analyzer.models.mean_variance import MeanVarianceResult
from portfolio_analyzer.models.money_market import MoneyMarketYield, money_market_yield

__all__ = [
    "BlackLittermanResult",
    "BlendResult",
    "BondEffect",
    "FixedIncomePosition",
    "FrontierPoints",
    "MeanVarianceResult",
    "MoneyMarketYield",
    "OptimalPoint",
    "ResolvedView",
    "ViewDiagnostic",
    "aggregate_fixed_income",
    "apply_scenario",
    "black_litterman",
    "blend_with_fixed_income",
    "bond_effect",
    "build_view_matrices",
    "frontier",
    "ledoit_wolf",
    "max_feasible_return",
    "mean_variance",
    "money_market_yield",
    "optimal_points",
    "parameters",
    "portfolio_metrics",
    "prior_weights",
    "random_cloud",
    "shrunk_expected_returns",
]
