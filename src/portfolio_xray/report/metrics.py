"""The headline numbers of an analysis, in one typed object.

:func:`from_analysis` reads them off a finished
:class:`~portfolio_xray.pipeline.PortfolioAnalysis`; nothing is computed
again except what the analysis does not keep (which funds amplify risk, the
window of the drawdown). A number the analysis could not produce is ``None``,
and the rules that need it simply do not apply.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from portfolio_xray.config.models import AppConfig

if TYPE_CHECKING:
    from portfolio_xray.pipeline import PortfolioAnalysis

__all__ = ["Metrics", "from_analysis"]

MONTE_CARLO_METHOD = "multivariate"
"""The Monte Carlo variant the headline numbers come from."""
INERT_SHIFT = 0.05
"""A Black-Litterman view that moves its asset by less than this share of the
distance to the view is inert."""


@dataclass(frozen=True)
class Metrics:
    # --- optimisation
    mv_return: float | None = None
    mv_vol: float | None = None
    mv_sharpe: float | None = None
    bl_sharpe: float | None = None
    n_views: int = 0
    inert_views: tuple[str, ...] = ()
    bl_max_deviation: float | None = None
    # --- Monte Carlo (multivariate)
    mc_cagr: float | None = None
    mc_p5: float | None = None
    mc_p50: float | None = None
    mc_p95: float | None = None
    mc_cvar5: float | None = None
    mc_prob_below_capital: float | None = None
    mc_horizon_years: int | None = None
    # --- stress
    worst_name: str | None = None
    worst_kind: str | None = None
    worst_pct: float | None = None
    worst_eur: float | None = None
    mean_pct: float | None = None
    mean_historical_pct: float | None = None
    stress_uncovered: dict[str, float] = field(default_factory=dict)
    """Scenario -> share of the funds with no data for it."""
    # --- risk
    sleeve_vol: float | None = None
    total_vol: float | None = None
    enb: float | None = None
    n_assets: int | None = None
    diversification_ratio: float | None = None
    top_risk_ticker: str | None = None
    top_risk_share: float | None = None
    risk_amplifiers: tuple[str, ...] = ()
    max_dd: float | None = None
    max_dd_from: str | None = None
    max_dd_to: str | None = None
    # --- currency and factors
    usd_share: float | None = None
    eur_share: float | None = None
    jpy_share: float | None = None
    factor_beta: dict[str, float] = field(default_factory=dict)
    # --- look-through
    hhi_funds: float | None = None
    enb_funds: float | None = None
    coverage: float | None = None
    approximate: bool = False
    us_holdings_share: float | None = None
    hhi_companies: float | None = None
    enb_companies: float | None = None
    top10_share: float | None = None
    highlight_group: str = ""
    highlight_portfolio: float | None = None
    highlight_equity: float | None = None
    highlight_benchmark: float | None = None
    overlap_multi_share: float | None = None
    overlap_double_eur: float | None = None
    overlap_max: float | None = None
    overlap_max_pair: str | None = None
    overlap_max_pair_weight: float | None = None
    """Overlap of the weights in the pair with the largest shared amount."""
    overlap_weight_max: float | None = None
    overlap_weight_max_pair: str | None = None
    # --- frontier
    current_return: float | None = None
    current_vol: float | None = None
    current_sharpe: float | None = None
    max_sharpe: float | None = None
    min_vol: float | None = None


def _bare(ticker: str) -> str:
    return ticker.split(".")[0]


def from_analysis(analysis: PortfolioAnalysis, config: AppConfig) -> Metrics:
    """The metrics of ``analysis``; thresholds and the highlight group come
    from ``config``."""
    thresholds = config.model.thresholds
    fields: dict[str, object] = {}

    mv, bl = analysis.mean_variance, analysis.black_litterman
    fields |= {
        "mv_return": mv.expected_return,
        "mv_vol": mv.expected_vol,
        "mv_sharpe": mv.sharpe,
        "bl_sharpe": bl.sharpe,
        "n_views": len(bl.view_diagnostics),
        "inert_views": tuple(
            d.view.label
            for d in bl.view_diagnostics
            if not math.isnan(d.shift) and abs(d.shift) < INERT_SHIFT
        ),
        "bl_max_deviation": bl.max_deviation_from_prior,
    }

    summary = analysis.monte_carlo.summaries.get(MONTE_CARLO_METHOD)
    if summary is not None:
        fields |= {
            "mc_cagr": summary.cagr,
            "mc_p5": summary.percentiles.get(5),
            "mc_p50": summary.percentiles.get(50),
            "mc_p95": summary.percentiles.get(95),
            "mc_cvar5": summary.cvar5,
            "mc_prob_below_capital": summary.prob_below_capital,
        }

    stress = analysis.stress
    # scenarios with too little data have no loss: they are neither the worst nor a zero
    losses = [(r, r.loss_pct) for r in stress.historical if r.loss_pct is not None]
    historical = [pct for _, pct in losses]
    losses += [(r, r.loss_pct) for r in stress.parametric if r.loss_pct is not None]
    if losses:
        worst, worst_pct = min(losses, key=lambda pair: pair[1])
        fields |= {
            "worst_name": worst.name,
            "worst_kind": worst.kind,
            "worst_pct": worst_pct,
            "worst_eur": worst.loss_amount,
            "mean_pct": float(np.mean([pct for _, pct in losses])),
        }
    if historical:
        fields["mean_historical_pct"] = float(np.mean(historical))
    fields["stress_uncovered"] = {name: share for name, (_, share) in stress.uncovered.items()}

    decomposition = analysis.risk_decomposition
    top = decomposition.sort_values("Risk_share", ascending=False).iloc[0]
    amplifiers = decomposition[decomposition["Ratio"] >= thresholds.ratio_amplify]
    fields |= {
        "sleeve_vol": analysis.portfolio_vol,
        "total_vol": analysis.bond_effect.total_vol,
        "enb": analysis.diversification["enb"],
        "n_assets": int(analysis.diversification["n_asset"]),
        "diversification_ratio": analysis.diversification["div_ratio"],
        "top_risk_ticker": str(top["Ticker"]),
        "top_risk_share": float(top["Risk_share"]),
        "risk_amplifiers": tuple(str(t) for t in amplifiers["Ticker"]),
        "max_dd": analysis.drawdown_portfolio.max_dd,
    }
    value = analysis.portfolio_value.dropna()
    if len(value):
        fields["max_dd_from"] = value.index[0].date().isoformat()
        fields["max_dd_to"] = value.index[-1].date().isoformat()

    fields |= {
        "usd_share": analysis.currency_metrics.get("usd_pct"),
        "eur_share": analysis.currency_metrics.get("eur_pct"),
        "jpy_share": analysis.currency_metrics.get("jpy_pct"),
        "factor_beta": dict(analysis.factor_beta),
    }

    lookthrough = analysis.lookthrough
    if lookthrough is not None:
        c = lookthrough.concentration
        fields |= {
            "hhi_funds": c.hhi_funds,
            "enb_funds": c.effective_funds,
            "coverage": lookthrough.coverage_summary.fraction,
            "approximate": lookthrough.coverage_summary.approximate,
            "us_holdings_share": _share(c.country_shares, "United States"),
            "hhi_companies": c.hhi_companies,
            "enb_companies": c.effective_companies,
            "top10_share": c.top_shares.get(10),
            "highlight_group": config.model.lookthrough.highlight_group.name,
            "highlight_portfolio": c.highlight_portfolio,
            "highlight_equity": c.highlight_equity,
            "highlight_benchmark": c.highlight_benchmark,
        }
        if lookthrough.overlap is not None:
            fields |= {
                "overlap_multi_share": lookthrough.overlap.multi_share,
                "overlap_double_eur": lookthrough.overlap.double_eur,
            }
        if len(lookthrough.pairs):
            pairs = lookthrough.pairs
            first = pairs.iloc[0]
            closest = pairs.iloc[int(pairs["weight_overlap"].argmax())]
            fields |= {
                "overlap_max": float(first["share_min"]),
                "overlap_max_pair": f"{_bare(first['fund_a'])}/{_bare(first['fund_b'])}",
                "overlap_max_pair_weight": float(first["weight_overlap"]),
                "overlap_weight_max": float(closest["weight_overlap"]),
                "overlap_weight_max_pair": (
                    f"{_bare(closest['fund_a'])}/{_bare(closest['fund_b'])}"
                ),
            }

    frontier = analysis.frontier
    ret, vol, sharpe = frontier.current
    fields |= {"current_return": ret, "current_vol": vol, "current_sharpe": sharpe}
    if frontier.points.max_sharpe is not None:
        fields["max_sharpe"] = frontier.points.max_sharpe.sharpe
    if frontier.points.min_vol is not None:
        fields["min_vol"] = frontier.points.min_vol.vol

    fields["mc_horizon_years"] = config.model.monte_carlo.horizon_years
    return Metrics(**fields)  # type: ignore[arg-type]


def _share(shares: object, key: str) -> float | None:
    try:
        return float(shares[key])  # type: ignore[index]
    except (KeyError, TypeError):
        return None
