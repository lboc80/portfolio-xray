"""Risk analytics: decomposition, drawdown, rolling metrics, tail risk and
stress testing. See ``ARCHITECTURE.md`` §3.6 for the legacy symbol map.

The equity/fixed-income blend used by the risk-decomposition report (legacy
``_rd_effetto_bond``) is not part of this package: it is
``portfolio_analyzer.models.blend.bond_effect``, shared with the
Black-Litterman/MV "total performance" blend.
"""

from __future__ import annotations

from portfolio_analyzer.risk.currency import exposure, exposure_metrics
from portfolio_analyzer.risk.decomposition import decompose, diversification_metrics
from portfolio_analyzer.risk.drawdown import (
    DrawdownResult,
    PortfolioDrawdown,
    analyse_panel,
    max_drawdown,
)
from portfolio_analyzer.risk.factors import factor_betas
from portfolio_analyzer.risk.montecarlo import (
    MonteCarloParameters,
    MonteCarloSummary,
    estimate_parameters,
    market_history,
    rebalance_steps,
    simulate_bootstrap,
    simulate_gbm,
    simulate_multivariate,
    summarise,
)
from portfolio_analyzer.risk.rolling import RollingWindow, rolling_metrics
from portfolio_analyzer.risk.stress import (
    StressResult,
    covers_start,
    estimate_betas,
    historical_replay,
    period_change,
    price_change_for_shock,
    run_historical,
    run_parametric,
    uncovered_weights,
)
from portfolio_analyzer.risk.tail import cvar_historic, cvar_parametric

__all__ = [
    "DrawdownResult",
    "MonteCarloParameters",
    "MonteCarloSummary",
    "PortfolioDrawdown",
    "RollingWindow",
    "StressResult",
    "analyse_panel",
    "covers_start",
    "cvar_historic",
    "cvar_parametric",
    "decompose",
    "diversification_metrics",
    "estimate_betas",
    "estimate_parameters",
    "exposure",
    "exposure_metrics",
    "factor_betas",
    "historical_replay",
    "market_history",
    "max_drawdown",
    "period_change",
    "price_change_for_shock",
    "rebalance_steps",
    "rolling_metrics",
    "run_historical",
    "run_parametric",
    "simulate_bootstrap",
    "simulate_gbm",
    "simulate_multivariate",
    "summarise",
    "uncovered_weights",
]
