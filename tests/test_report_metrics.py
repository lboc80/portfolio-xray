"""The metrics read off the reference run match the ones the legacy suite
fed to its conclusions."""

from __future__ import annotations

from typing import Any

import pytest

from portfolio_analyzer.config import AppConfig
from portfolio_analyzer.report.metrics import Metrics, from_analysis
from tests.test_pipeline import analysis, scenario  # noqa: F401  (module fixtures)

# legacy key -> Metrics field
RENAMED = {
    "mv_ret": "mv_return",
    "mv_vol": "mv_vol",
    "mv_sharpe": "mv_sharpe",
    "bl_sharpe": "bl_sharpe",
    "n_views": "n_views",
    "cagr_mediano_mv": "mc_cagr",
    "p5_mv": "mc_p5",
    "p50_mv": "mc_p50",
    "p95_mv": "mc_p95",
    "cvar5_mv": "mc_cvar5",
    "prob_sotto_capitale": "mc_prob_below_capital",
    "peggiore_pct": "worst_pct",
    "peggiore_eur": "worst_eur",
    "media_pct": "mean_pct",
    "media_storici_pct": "mean_historical_pct",
    "vol_equity": "sleeve_vol",
    "vol_tot": "total_vol",
    "enb": "enb",
    "n_asset": "n_assets",
    "div_ratio": "diversification_ratio",
    "top_ticker": "top_risk_ticker",
    "top_pct_rischio": "top_risk_share",
    "max_dd_port": "max_dd",
    "max_dd_da": "max_dd_from",
    "max_dd_a": "max_dd_to",
    "usd_pct": "usd_share",
    "eur_pct": "eur_share",
    "jpy_pct": "jpy_share",
    "hhi_etf": "hhi_funds",
    "enb_etf": "enb_funds",
    "lookthrough_copertura": "coverage",
    "lookthrough_approssimato": "approximate",
    "usa_titoli_pct": "us_holdings_share",
    "hhi_titoli": "hhi_companies",
    "enb_titoli": "enb_companies",
    "peso_top10": "top10_share",
    "peso_mag7": "highlight_portfolio",
    "peso_mag7_az": "highlight_equity",
    "mag7_bench": "highlight_benchmark",
    "overlap_quota_multi": "overlap_multi_share",
    "overlap_eur_doppi": "overlap_double_eur",
    "overlap_max": "overlap_max",
    "overlap_coppia_max": "overlap_max_pair",
    "my_ret": "current_return",
    "my_vol": "current_vol",
    "my_sharpe": "current_sharpe",
    "maxsharpe_sharpe": "max_sharpe",
    "minvol_vol": "min_vol",
}


@pytest.fixture(scope="module")
def metrics(analysis: Any, example_config: AppConfig) -> Metrics:  # noqa: F811
    return from_analysis(analysis, example_config)


def test_the_metrics_match_the_legacy_ones(metrics: Metrics, reference: dict[str, Any]) -> None:
    legacy = reference["conclusions"]["merged_metrics"]
    for key, name in RENAMED.items():
        if key not in legacy:
            continue
        got, want = getattr(metrics, name), legacy[key]
        if isinstance(want, float):
            assert got == pytest.approx(want, rel=1e-2), key
        else:
            assert got == want, key


def test_lists_and_dicts_match_the_legacy_ones(metrics: Metrics, reference: dict[str, Any]) -> None:
    legacy = reference["conclusions"]["merged_metrics"]
    assert list(metrics.inert_views) == legacy["bl_view_inerti"]
    assert list(metrics.risk_amplifiers) == legacy["amplificatori"]
    assert metrics.factor_beta == pytest.approx(legacy["factor_beta"], rel=1e-2)
    assert metrics.stress_uncovered == legacy["stress_scoperti"]
    assert metrics.worst_kind == "historical" and legacy["peggiore_tipo"] == "storico"
    assert metrics.worst_name is not None and "2008" in metrics.worst_name
