"""End-to-end orchestration: import → prices → every analysis.

This is the one place in the package that is allowed to know about all of
``config``, ``importers``, ``prices``, ``models``, ``fixed_income`` and
``risk`` at once. Everything it calls is a pure, already-tested function or a
thin, injectable price provider; this module's own job is just correct
wiring and one round of live-network fetching.

Positions are keyed by ISIN everywhere `config.instruments`/`config.bonds`
are consulted, and by ticker everywhere else (matching the legacy script and
every Phase 1-3 regression test, which compare against a ticker-keyed
fixture). The switch happens once, right after the portfolio is imported and
classified.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from portfolio_xray.config.models import (
    AppConfig,
    BondConfig,
    FrontierScenario,
    InstrumentConfig,
)
from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.fixed_income.duration import modified_duration
from portfolio_xray.fixed_income.settlement import settlement_date
from portfolio_xray.fixed_income.ytm import yield_to_maturity
from portfolio_xray.importers.standard import load_portfolio
from portfolio_xray.instruments.borsa_italiana import BorsaItaliana
from portfolio_xray.instruments.currency import quote_currency
from portfolio_xray.instruments.resolver import IsinResolver, overrides_from_config
from portfolio_xray.lookthrough.aggregate import (
    Concentration,
    CoverageSummary,
    FundInput,
    build_lookthrough,
    by_company,
    concentration_metrics,
    coverage_summary,
)
from portfolio_xray.lookthrough.base import HttpGet
from portfolio_xray.lookthrough.currency import exposure_from_holdings
from portfolio_xray.lookthrough.facts_cache import CachedFacts
from portfolio_xray.lookthrough.fetch import holdings_for_instrument
from portfolio_xray.lookthrough.issuers import etfcompare
from portfolio_xray.lookthrough.overlap import (
    OverlapSummary,
    overlap_summary,
    pairwise_overlap,
    venn_geometry,
)
from portfolio_xray.models import black_litterman, frontier, mean_variance
from portfolio_xray.models.black_litterman import BlackLittermanResult, ResolvedView
from portfolio_xray.models.blend import (
    BlendResult,
    BondEffect,
    FixedIncomePosition,
    aggregate_fixed_income,
    blend_with_fixed_income,
    bond_effect,
)
from portfolio_xray.models.covariance import ledoit_wolf
from portfolio_xray.models.frontier import FrontierPoints
from portfolio_xray.models.mean_variance import MeanVarianceResult, NetOfTaxResult
from portfolio_xray.models.money_market import money_market_yield
from portfolio_xray.portfolio.aggregate import (
    bond_values as portfolio_bond_values,
)
from portfolio_xray.portfolio.aggregate import (
    classify,
    derive_bounds,
    fund_values,
    mark_to_market,
)
from portfolio_xray.portfolio.infer import complete_config, is_bond_like, position_size
from portfolio_xray.portfolio.schema import Portfolio, Position
from portfolio_xray.portfolio.tax import position_gains, sale_tax, tax_rates
from portfolio_xray.prices.base import Interval, Period
from portfolio_xray.prices.ecb import EcbFxProvider
from portfolio_xray.prices.fx import eurusd
from portfolio_xray.prices.fx import to_eur as fx_to_eur
from portfolio_xray.prices.http import http_get
from portfolio_xray.prices.justetf import JustEtfProvider
from portfolio_xray.prices.panel import SeriesFetcher, estimation_panel, model_panel
from portfolio_xray.prices.splice import build_extended_panel
from portfolio_xray.prices.yahoo import YahooProvider
from portfolio_xray.risk.currency import exposure as currency_exposure
from portfolio_xray.risk.currency import exposure_metrics as currency_exposure_metrics
from portfolio_xray.risk.decomposition import decompose, diversification_metrics
from portfolio_xray.risk.drawdown import PortfolioDrawdown, analyse_panel
from portfolio_xray.risk.factors import factor_betas
from portfolio_xray.risk.montecarlo import (
    MonteCarloParameters,
    MonteCarloSummary,
    estimate_parameters,
    market_history,
    simulate_bootstrap,
    simulate_gbm,
    simulate_multivariate,
    summarise,
)
from portfolio_xray.risk.rolling import RollingWindow, rolling_metrics
from portfolio_xray.risk.stress import (
    FactorSensitivities,
    StressResult,
    estimate_betas,
    estimate_factor_sensitivities,
    historical_replay,
    run_historical,
    run_parametric,
    uncovered_weights,
)

__all__ = [
    "STAGES",
    "LookthroughSection",
    "PortfolioAnalysis",
    "ProgressCallback",
    "fetch_fund_holdings",
    "run_analysis",
    "run_lookthrough",
]

ProgressCallback = Callable[[str], None]
"""Called with a short English label before each stage starts (for a CLI
progress indicator); may be ``None``."""


# ------------------------------------------------------------------ result
@dataclass(frozen=True)
class ReconciledBond:
    """One held bond with its config and computed YTM/duration."""

    isin: str
    config: BondConfig
    market_value: float
    ytm: float
    modified_duration: float
    vol: float


@dataclass(frozen=True)
class StressSection:
    replay: dict[str, dict[str, tuple[float | None, str]]]
    uncovered: dict[str, tuple[list[str], float]]
    betas: dict[str, float]
    historical: list[StressResult]
    parametric: list[StressResult]
    factor_sensitivities: dict[str, FactorSensitivities]
    """Per parametric scenario name, for scenarios that carry a factor shock."""


@dataclass(frozen=True)
class MonteCarloSection:
    parameters: MonteCarloParameters
    invested_capital: float
    trajectories: dict[str, np.ndarray]
    summaries: dict[str, MonteCarloSummary]


@dataclass(frozen=True)
class ScenarioResult:
    """One what-if reallocation on the frontier."""

    name: str
    metrics: tuple[float, float, float] | None
    """``(ret, vol, sharpe)`` gross of tax; ``None`` when the scenario was skipped."""
    info: str
    tax: float = 0.0
    """Tax on the gains realised by the sales, EUR."""
    out_of_bounds: tuple[str, ...] = ()
    """Weights outside the bounds: such a scenario is a free comparison, not
    an admissible allocation."""
    delta_sharpe: float | None = None


@dataclass(frozen=True)
class FrontierSection:
    mu: pd.Series
    cov: pd.DataFrame
    current: tuple[float, float, float]
    points: FrontierPoints
    scenarios: list[ScenarioResult]


@dataclass(frozen=True)
class TaxAwareSection:
    """Mean-variance net of the tax cost of selling (gross return/Sharpe; the
    cost is in the objective)."""

    result: NetOfTaxResult
    current_weights: dict[str, float]
    gain_per_euro: dict[str, float]
    tax_rate: dict[str, float]
    tax_due: float
    """Tax to pay on the implied sales, EUR."""
    turnover: float
    """Share of the sleeve that moves."""


@dataclass(frozen=True)
class LookthroughSection:
    """What the funds hold, aggregated: companies, countries, sectors,
    concentration and overlap."""

    rows: pd.DataFrame
    coverage: pd.DataFrame
    coverage_summary: CoverageSummary
    companies: pd.DataFrame
    concentration: Concentration
    pairs: pd.DataFrame
    venn: pd.DataFrame
    overlap: OverlapSummary | None


@dataclass(frozen=True)
class PortfolioAnalysis:
    """Everything one run of the suite produces."""

    portfolio: Portfolio
    as_of: date
    total_value: float
    tickers: list[str]
    values: dict[str, float]
    """Fund values, ticker-keyed, CSV order."""
    bond_values: dict[str, float]
    """ISIN-keyed."""
    bounds: dict[str, tuple[float, float]]
    """Ticker-keyed."""
    bonds: list[ReconciledBond]
    mean_variance: MeanVarianceResult
    mean_variance_blend: BlendResult
    mean_variance_net_of_tax: TaxAwareSection | None
    black_litterman: BlackLittermanResult
    black_litterman_blend: BlendResult
    risk_decomposition: pd.DataFrame
    portfolio_vol: float
    diversification: dict[str, float]
    bond_effect: BondEffect
    drawdown_by_asset: pd.DataFrame
    drawdown_portfolio: PortfolioDrawdown
    portfolio_value: pd.Series
    """Buy-and-hold value of the fund sleeve over the full history (for the
    underwater chart)."""
    rolling: dict[int, RollingWindow | None]
    currency_exposure: dict[str, float]
    currency_metrics: dict[str, float]
    factor_beta: dict[str, float]
    stress: StressSection
    monte_carlo: MonteCarloSection
    frontier: FrontierSection
    lookthrough: LookthroughSection | None = None
    """``None`` when disabled, when no equity fund is left, or when the
    itemised holdings cover too little of the equity (see ``diagnostics``)."""
    diagnostics: Diagnostics = field(default_factory=Diagnostics)
    left_out_value: float = 0.0
    """Value of the positions that could not be analysed; ``total_value`` and
    every figure are about the rest."""


MIN_PRICES = 30
"""Daily prices below which a fund cannot be analysed (about six weeks)."""


# ------------------------------------------------------------------ entry point
STAGES: tuple[str, ...] = (
    "Importing portfolio",
    "Connecting to price sources",
    "Building the 10-year price panel",
    "Building the full-history price panel",
    "Reconciling fixed income",
    "Mean-variance optimisation",
    "Black-Litterman optimisation",
    "Decomposing risk",
    "Analysing drawdown and rolling metrics",
    "Aggregating currency exposure",
    "Estimating factor exposure",
    "Running the stress test",
    "Running Monte Carlo simulations",
    "Computing the efficient frontier",
    "Looking through the funds",
    "Done",
)
"""The labels ``run_analysis`` passes to ``progress``, in order."""


def run_analysis(
    config: AppConfig,
    portfolio_path: str | Path,
    as_of: date | None = None,
    progress: ProgressCallback | None = None,
) -> PortfolioAnalysis:
    """Run every analysis on the portfolio in ``portfolio_path``.

    Fetches live prices unless the caller has patched the network (see
    ``portfolio_xray.testing.fakes.activate`` for tests). ``as_of``
    defaults to the portfolio's extraction date, else today.
    """
    diagnostics = Diagnostics()

    def stage(label: str) -> None:
        if progress is not None:
            progress(label)

    stage("Importing portfolio")
    raw, config = infer_configuration(config, portfolio_path, diagnostics)
    resolved_as_of = _resolve_as_of(as_of, raw)

    stage("Connecting to price sources")
    isin_by_ticker, ticker_by_isin = _ticker_maps(config)
    held = [p.isin for p in raw.positions if p.isin in config.instruments]
    held_tickers = [ticker_by_isin[isin] for isin in held]
    fetcher, to_eur = _build_sources(
        config, held_tickers, isin_by_ticker, resolved_as_of, diagnostics
    )
    unpriced = [
        isin
        for isin in held
        if not _has_prices(
            fetcher, config.instruments[isin], ticker_by_isin[isin], config.model.proxy_extension
        )
    ]
    raw, config, left_out_value = _leave_out(raw, config, unpriced, diagnostics)
    portfolio = classify(raw, config, diagnostics)

    isin_by_ticker, ticker_by_isin = _ticker_maps(config)
    fund_values_isin = fund_values(portfolio)
    tickers = [ticker_by_isin[isin] for isin in fund_values_isin]
    values = {ticker_by_isin[isin]: v for isin, v in fund_values_isin.items()}
    bond_vals = portfolio_bond_values(portfolio)
    total_value = portfolio.total_value
    equity_total = sum(values.values())
    equity_share = equity_total / total_value if total_value else 0.0

    bounds_isin = derive_bounds(fund_values_isin, config)
    bounds = {ticker_by_isin[isin]: b for isin, b in bounds_isin.items()}
    cash_like = {t for t, cfg in config.instruments.items() if cfg.cash_like}
    cash_like_tickers = {ticker_by_isin[i] for i in cash_like if i in ticker_by_isin}

    proxies = {t: config.instruments[isin_by_ticker[t]].proxy for t in tickers}
    fallbacks = {t: config.instruments[isin_by_ticker[t]].proxy_fallback for t in tickers}

    stage("Building the 10-year price panel")
    model = config.model
    panel_10y = model_panel(
        tickers,
        years=model.history_years,
        fetch=fetcher.get,
        to_eur=to_eur,
        proxies=proxies,
        fallbacks=fallbacks,
        min_months_direct=model.min_months_direct,
        use_extension=model.proxy_extension,
        diagnostics=diagnostics,
    )
    weekly_10y, freq_10y = estimation_panel(panel_10y, weekly=model.weekly_covariance)

    stage("Building the full-history price panel")
    panel_full = model_panel(
        tickers,
        years=None,
        fetch=fetcher.get,
        to_eur=to_eur,
        proxies=proxies,
        fallbacks=fallbacks,
        min_months_direct=model.min_months_direct,
        use_extension=model.proxy_extension,
        diagnostics=diagnostics,
    )
    weekly_full, freq_full = estimation_panel(panel_full, weekly=model.weekly_covariance)

    stage("Reconciling fixed income")
    bonds = _reconcile_bonds(config, bond_vals, resolved_as_of, model.fixed_income_vol_default)
    fi_positions = [FixedIncomePosition(b.market_value, b.ytm, b.vol) for b in bonds]

    cash_yields = _money_market_yields(config, fetcher, cash_like_tickers, diagnostics)

    stage("Mean-variance optimisation")
    mv = mean_variance.optimise(
        weekly_10y,
        bounds,
        freq_10y,
        risk_free_rate=model.risk_free_rate,
        long_term_return=model.long_term_return,
        shrink_historical=model.mu_shrink_historical,
        shrink_anchor=model.mu_shrink_anchor,
        mu_floor=model.mu_floor,
        mu_cap=model.mu_cap,
        mu_discount=model.mu_discount,
        cash_like_yields=cash_yields,
    )
    mv_blend = blend_with_fixed_income(
        mv.expected_return,
        mv.expected_vol,
        equity_share,
        fi_positions,
        total_value,
        model.risk_free_rate,
    )

    mv_net = None
    if model.mv_tax_cost:
        mv_net = _run_tax_aware_mv(
            config,
            portfolio,
            weekly_10y,
            freq_10y,
            bounds,
            values,
            tickers,
            isin_by_ticker,
            cash_yields,
            diagnostics,
        )

    stage("Black-Litterman optimisation")
    last_prices = {
        isin: _last_close(fetcher, ticker_by_isin.get(isin, ""), to_eur)
        for isin in fund_values_isin
    }
    price_sources = {
        isin: fetcher.price_source_by_ticker.get(t, "")
        for isin, t in ((i, ticker_by_isin[i]) for i in fund_values_isin)
    }
    mtm_isin = mark_to_market(portfolio, last_prices, diagnostics, price_sources)
    current_values = {ticker_by_isin[isin]: v for isin, v in mtm_isin.items()}
    views = _resolve_views(config, ticker_by_isin, diagnostics)
    bl_cfg = model.black_litterman
    benchmark_ticker = _benchmark_ticker(config, bl_cfg.benchmark, ticker_by_isin)
    bl = black_litterman.optimise(
        weekly_10y,
        bounds,
        current_values,
        views,
        freq_10y,
        delta=bl_cfg.delta,
        prior_rf=model.risk_free_rate if bl_cfg.prior_rf is None else bl_cfg.prior_rf,
        risk_free_rate=model.risk_free_rate,
        prior_mode=bl_cfg.prior,
        benchmark=benchmark_ticker,
        omega_method=bl_cfg.omega_method,
    )
    bl_blend = blend_with_fixed_income(
        bl.expected_return,
        bl.expected_vol,
        equity_share,
        fi_positions,
        total_value,
        model.risk_free_rate,
    )

    stage("Decomposing risk")
    cov_full = ledoit_wolf(weekly_full, freq_full)
    decomp_df, port_vol, weights_arr, asset_vols = decompose(cov_full, values)
    diversification = diversification_metrics(decomp_df, weights_arr, asset_vols, port_vol)
    bond_eff = bond_effect(port_vol, equity_share, fi_positions, total_value)

    stage("Analysing drawdown and rolling metrics")
    per_asset_dd, port_dd, port_val = analyse_panel(panel_full, values)
    rolling, _daily_returns = rolling_metrics(
        port_val, list(model.rolling_windows_months), model.risk_free_rate
    )

    stage("Aggregating currency exposure")
    fund_holdings = fetch_fund_holdings(config, values, isin_by_ticker, diagnostics=diagnostics)
    currency_map = _currency_map(config, tickers, isin_by_ticker, fund_holdings, diagnostics)
    exposure, _missing_currency = currency_exposure(values, bond_vals, currency_map)
    currency_metrics = currency_exposure_metrics(exposure, total_value)

    stage("Estimating factor exposure")
    factor_beta = _run_factors(config, fetcher, tickers, isin_by_ticker, values, cash_like_tickers)

    stage("Running the stress test")
    stress = _run_stress(
        config,
        fetcher,
        to_eur,
        tickers,
        proxies,
        fallbacks,
        values,
        bond_vals,
        bonds,
        cash_like_tickers,
        diagnostics,
        total_value,
    )

    stage("Running Monte Carlo simulations")
    monte_carlo = _run_montecarlo(
        config,
        fetcher,
        to_eur,
        tickers,
        proxies,
        fallbacks,
        values,
        bond_vals,
        fi_positions,
        equity_total,
        total_value,
        cash_yields,
        resolved_as_of,
        diagnostics,
    )

    stage("Computing the efficient frontier")
    frontier_section = _run_frontier(
        config,
        portfolio,
        weekly_10y,
        freq_10y,
        bounds,
        values,
        tickers,
        isin_by_ticker,
        cash_yields,
        diagnostics,
    )

    stage("Looking through the funds")
    lookthrough = run_lookthrough(
        config,
        values,
        total_value,
        isin_by_ticker,
        benchmark=_benchmark_ticker(config, model.black_litterman.benchmark, ticker_by_isin),
        fetched=fund_holdings,
        diagnostics=diagnostics,
    )

    stage("Done")
    return PortfolioAnalysis(
        portfolio=portfolio,
        as_of=resolved_as_of,
        total_value=total_value,
        tickers=tickers,
        values=values,
        bond_values=bond_vals,
        bounds=bounds,
        bonds=bonds,
        mean_variance=mv,
        mean_variance_blend=mv_blend,
        mean_variance_net_of_tax=mv_net,
        black_litterman=bl,
        black_litterman_blend=bl_blend,
        risk_decomposition=decomp_df,
        portfolio_vol=port_vol,
        diversification=diversification,
        bond_effect=bond_eff,
        drawdown_by_asset=per_asset_dd,
        drawdown_portfolio=port_dd,
        portfolio_value=port_val,
        rolling=rolling,
        currency_exposure=exposure,
        currency_metrics=currency_metrics,
        factor_beta=factor_beta,
        stress=stress,
        monte_carlo=monte_carlo,
        frontier=frontier_section,
        lookthrough=lookthrough,
        diagnostics=diagnostics,
        left_out_value=left_out_value,
    )


# ------------------------------------------------------------------ helpers
def _equity_values(config: AppConfig, values: dict[str, float]) -> dict[str, float]:
    """The fund positions that are looked through: not the cash-like funds,
    nor those known to hold bonds, commodities or anything but equity."""
    excluded = {c.ticker for c in config.instruments.values() if c.cash_like and c.ticker}
    excluded |= set(_not_equity(config, values))
    return {t: v for t, v in values.items() if t not in excluded}


def _not_equity(config: AppConfig, values: dict[str, float]) -> list[str]:
    """The funds held, other than cash-like ones, whose asset class is not equity."""
    return [
        c.ticker
        for c in config.instruments.values()
        if c.ticker in values and not c.cash_like and c.asset_class not in (None, "equity")
    ]


def fetch_fund_holdings(
    config: AppConfig,
    values: dict[str, float],
    isin_by_ticker: dict[str, str],
    *,
    get: HttpGet = http_get,
    now: Callable[[], datetime] = datetime.now,
    diagnostics: Diagnostics | None = None,
) -> list[FundInput]:
    """The holdings of every looked-through fund (empty when the look-through
    is disabled). Shared by the currency exposure and :func:`run_lookthrough`
    so nothing is downloaded twice."""
    cfg = config.model.lookthrough
    if not cfg.enabled:
        return []
    funds: list[FundInput] = []
    for ticker, value in _equity_values(config, values).items():
        isin = isin_by_ticker.get(ticker, ticker)
        instrument = config.instruments.get(isin)
        held = holdings_for_instrument(
            ticker,
            isin,
            instrument.holdings_sources if instrument else [],
            holdings_dir=Path(cfg.holdings_dir),
            cache_days=cfg.cache_days,
            get=get,
            now=now,
            reject_countries=instrument.holdings_reject_countries if instrument else (),
            use_default_chain=True,
            diagnostics=diagnostics,
        )
        funds.append(FundInput(ticker, value, held))
    return funds


def run_lookthrough(
    config: AppConfig,
    values: dict[str, float],
    total_value: float,
    isin_by_ticker: dict[str, str],
    *,
    benchmark: str | None = None,
    fetched: Sequence[FundInput] | None = None,
    get: HttpGet = http_get,
    now: Callable[[], datetime] = datetime.now,
    diagnostics: Diagnostics | None = None,
) -> LookthroughSection | None:
    """Look through the equity funds to the companies, countries and sectors
    behind them, and measure concentration and overlap.

    ``values`` are all fund positions (ticker-keyed); cash-like funds count
    for the concentration between funds but are not looked through. Returns
    ``None`` (with a diagnostic) when the look-through is disabled, there is
    no equity fund, or the itemised holdings cover less of the equity than
    ``lookthrough.min_coverage``: companies, countries and sectors would not
    be representative.
    """
    diag = diagnostics if diagnostics is not None else Diagnostics()
    cfg = config.model.lookthrough
    if not cfg.enabled:
        return None
    if not_equity := _not_equity(config, values):
        tickers = ", ".join(not_equity)
        diag.info(
            "lookthrough_not_equity",
            f"{tickers}: not equity funds, so they are outside the look-through; its"
            " percentages of the equity are about the other funds.",
            tickers=tickers,
        )
    if not _equity_values(config, values):
        diag.info("lookthrough_no_equity", "No equity fund to look through.")
        return None
    funds = (
        list(fetched)
        if fetched is not None
        else fetch_fund_holdings(config, values, isin_by_ticker, get=get, now=now, diagnostics=diag)
    )

    rows, coverage = build_lookthrough(funds)
    summary = coverage_summary(coverage)
    if summary.fraction < cfg.min_coverage:
        diag.warn(
            "lookthrough_low_coverage",
            f"Holdings cover only {summary.fraction:.0%} of the equity "
            f"(minimum {cfg.min_coverage:.0%}): companies, countries and sectors "
            "would not be representative, so they are skipped.",
            coverage=summary.fraction,
            minimum=cfg.min_coverage,
        )
        return None

    companies = by_company(rows)
    concentration = concentration_metrics(
        values,
        rows,
        companies,
        total_value,
        highlight_patterns=cfg.highlight_group.patterns,
        benchmark=benchmark,
    )
    pairs, _ = pairwise_overlap(rows)
    return LookthroughSection(
        rows=rows,
        coverage=coverage,
        coverage_summary=summary,
        companies=companies,
        concentration=concentration,
        pairs=pairs,
        venn=venn_geometry(pairs),
        overlap=overlap_summary(rows),
    )


def infer_configuration(
    config: AppConfig, portfolio_path: str | Path, diagnostics: Diagnostics
) -> tuple[Portfolio, AppConfig]:
    """Read the portfolio and complete ``config`` with what its file implies.

    Returns the raw portfolio and the configuration with an inferred entry for
    every fund ``config`` does not describe (see
    :func:`portfolio_xray.portfolio.infer.complete_config`).
    """
    raw = load_portfolio(portfolio_path)
    raw = _value_from_market(raw, config, diagnostics)
    resolver = IsinResolver(
        config.sources.openfigi,
        overrides_from_config(config),
        cache_file=_ticker_cache(config),
        diagnostics=diagnostics,
    )
    lookthrough = config.model.lookthrough
    facts = CachedFacts(
        Path(lookthrough.holdings_dir) / "facts.json", lookthrough.cache_days, etfcompare.fund_facts
    )
    listed = None
    if config.sources.borsa_italiana.enabled:
        listed = BorsaItaliana(
            Path(lookthrough.holdings_dir) / "bonds.json", config.sources.borsa_italiana.cache_days
        )
    return raw, complete_config(config, raw, resolver, diagnostics, facts=facts, listed=listed)


def _value_from_market(raw: Portfolio, config: AppConfig, diagnostics: Diagnostics) -> Portfolio:
    """Give a value to the positions that come without one.

    A portfolio typed into the web page has a quantity and an average cost but
    no value. A fund is worth its quantity at the last market price (in euro);
    a bond, which has no such price here, is worth its nominal at its average
    cost (a price per 100). Whatever cannot be priced is valued at cost, with
    a warning. Positions that already have a value, or no average cost, are
    left as they are.
    """
    unvalued = [p for p in raw.positions if p.value <= 0 and p.quantity > 0 and p.average_cost]
    if not unvalued:
        return raw

    # Its own resolver and diagnostics: the analysis proper resolves the same
    # ISINs again (from the cache this fills) and reports what it finds.
    resolver = IsinResolver(
        config.sources.openfigi,
        overrides_from_config(config),
        cache_file=_ticker_cache(config),
        diagnostics=Diagnostics(),
    )
    tickers: dict[str, str] = {}
    to_resolve: list[str] = []
    for p in unvalued:
        configured = config.instruments.get(p.isin)
        if p.isin in config.bond_isins or is_bond_like(p.name):
            continue
        if configured is not None and configured.ticker is not None:
            tickers[p.isin] = configured.ticker
        else:
            to_resolve.append(p.isin)
    tickers.update({i: t for i, t in resolver.resolve_many(to_resolve).items() if t})

    as_of = raw.extraction_date.date() if raw.extraction_date else date.today()
    last: dict[str, float | None] = {}
    if tickers:
        isin_by_ticker = {t: i for i, t in tickers.items()}
        instruments = {i: InstrumentConfig(ticker=t) for i, t in tickers.items()}
        known = config.model_copy(update={"instruments": {**instruments, **config.instruments}})
        fetcher, to_eur = _build_sources(
            known, list(isin_by_ticker), isin_by_ticker, as_of, Diagnostics()
        )
        last = {i: _last_close(fetcher, t, to_eur) for i, t in tickers.items()}

    valued: dict[str, Position] = {}
    for p in unvalued:
        cost = float(p.average_cost or 0.0)
        is_bond = p.isin not in tickers and (
            p.isin in config.bond_isins or is_bond_like(p.name) or p.isin in resolver.bonds
        )
        market = last.get(p.isin)
        if is_bond:
            value, price = round(p.quantity * cost / 100.0, 2), cost
            diagnostics.info(
                "bond_valued_at_cost",
                f"{p.name} ({p.isin}): valued at its average cost, EUR {value:,.2f}; "
                "a bond has no market price here, so its real value may differ.",
                isin=p.isin,
                name=p.name,
                value=f"{value:,.2f}",
            )
        elif market is not None and market > 0:
            value, price = round(p.quantity * market, 2), market
        else:
            value, price = round(p.quantity * cost, 2), cost
            diagnostics.warn(
                "fund_valued_at_cost",
                f"{p.name} ({p.isin}): no market price found, so it is valued at its "
                f"average cost, EUR {value:,.2f}.",
                isin=p.isin,
                name=p.name,
                value=f"{value:,.2f}",
            )
        valued[p.isin] = p.model_copy(update={"value": value, "price": price})
    positions = tuple(valued.get(p.isin, p) for p in raw.positions)
    return raw.model_copy(
        update={
            "positions": positions,
            "total_value": sum(p.value for p in positions) + raw.cash,
        }
    )


def _has_prices(
    fetcher: SeriesFetcher, instrument: InstrumentConfig, ticker: str, use_proxy: bool
) -> bool:
    """A fund can be analysed from its own prices or from those of its proxy."""
    names: list[str | None] = [ticker]
    if use_proxy and instrument.proxy:
        names += [instrument.proxy, instrument.proxy_fallback]
    for name in names:
        if name is None:
            continue
        series = fetcher.get(name, period="max", interval="1d")
        if series is not None and len(series) >= MIN_PRICES:
            return True
    return False


def _leave_out(
    portfolio: Portfolio, config: AppConfig, unpriced: Sequence[str], diagnostics: Diagnostics
) -> tuple[Portfolio, AppConfig, float]:
    """Drop the positions that cannot be analysed, so that the rest still is.

    These are the funds without prices and, when the configuration tolerates
    them (``portfolio.unknown_isin: warn``), the lines nothing describes.
    Returns the portfolio and configuration without them, and their value:
    it leaves the total too, rather than passing for cash.
    """
    for p in portfolio.positions:
        if p.isin not in unpriced:
            continue
        ticker = config.instruments[p.isin].ticker
        size = position_size(p, portfolio.total_value)
        diagnostics.warn(
            "fund_without_prices",
            f"{p.isin} ({p.name}), EUR {size['value']} ({size['share']} of the portfolio):"
            f" no usable price history for {ticker}, so it is left out; set another `ticker:`,"
            " `ticker_alternatives:` or a `proxy:` under `instruments:` to include it",
            isin=p.isin,
            name=p.name,
            ticker=ticker,
            **size,
        )
    undescribed: set[str] = set()
    if config.portfolio.unknown_isin == "warn":
        described = set(config.instruments) | config.bond_isins
        undescribed = {p.isin for p in portfolio.positions if p.isin not in described}
    out = undescribed | set(unpriced)
    if not out:
        return portfolio, config, 0.0

    left = [p for p in portfolio.positions if p.isin in out]
    kept = tuple(p for p in portfolio.positions if p.isin not in out)
    instruments = {i: c for i, c in config.instruments.items() if i not in out}
    sleeve = {p.isin: p.value for p in kept if p.isin in instruments}
    if not sleeve:
        raise ValueError(
            "no usable price history for any fund: "
            + ", ".join(f"{p.name} ({p.isin})" for p in left)
            + ". Set another listing in the configuration (ticker_alternatives) or a proxy."
        )
    config = config.model_copy(update={"instruments": instruments})
    if unpriced:
        config = _rebound(config, sleeve, diagnostics)
    value = sum(p.value for p in left)
    portfolio = portfolio.model_copy(
        update={"positions": kept, "total_value": portfolio.total_value - value}
    )
    return portfolio, config, value


def _rebound(config: AppConfig, sleeve: dict[str, float], diagnostics: Diagnostics) -> AppConfig:
    """Bounds that still make sense once funds have left the sleeve.

    Inferred bounds are recomputed around the new weights. Configured ones are
    kept unless no allocation can satisfy them any more.
    """
    around = derive_bounds(sleeve, config, mode="weight_pm")

    def with_bounds(isins: set[str], current: AppConfig) -> AppConfig:
        instruments = dict(current.instruments)
        for isin in isins:
            instruments[isin] = instruments[isin].model_copy(update={"bounds": around[isin]})
        return current.model_copy(update={"instruments": instruments})

    inferred = {str(d.context["isin"]) for d in diagnostics if d.code == "instrument_inferred"}
    config = with_bounds(inferred & set(sleeve), config)
    if config.model.bounds_mode != "fixed":
        return config
    bounds = derive_bounds(sleeve, config).values()
    if sum(lo for lo, _ in bounds) <= 1.0 + 1e-9 and sum(hi for _, hi in bounds) >= 1.0 - 1e-9:
        return config
    delta = f"{config.model.bounds_delta:.0%}"
    diagnostics.warn(
        "bounds_recomputed",
        "without the positions left out the configured bounds cannot be met, so the current"
        f" weight +- {delta} is used instead",
        delta=delta,
    )
    return with_bounds(set(sleeve), config)


def _ticker_cache(config: AppConfig) -> Path:
    """Where resolved tickers are remembered: the configured file, else next
    to the holdings cache."""
    configured = config.sources.openfigi.cache_file
    if configured:
        return Path(configured)
    return Path(config.model.lookthrough.holdings_dir) / "tickers.json"


def _currency_map(
    config: AppConfig,
    tickers: Sequence[str],
    isin_by_ticker: dict[str, str],
    funds: Sequence[FundInput],
    diagnostics: Diagnostics,
) -> dict[str, dict[str, float]]:
    """Currency exposure per ticker: the configured one, else derived from the
    countries of the fund's holdings, else the quote currency (assumed)."""
    frames = {f.ticker: f.holdings.frame for f in funds}
    out: dict[str, dict[str, float]] = {}
    for t in tickers:
        configured = config.instruments[isin_by_ticker[t]].currency_exposure
        if configured:
            out[t] = configured
            continue
        frame = frames.get(t)
        if frame is not None and not frame.empty:
            out[t] = exposure_from_holdings(frame)
            diagnostics.info(
                "currency_from_holdings",
                f"{t}: currency exposure derived from the countries of its holdings",
                ticker=t,
            )
        else:
            currency = quote_currency(t, config.sources.ticker_currency_overrides)
            out[t] = {currency: 1.0}
            diagnostics.warn(
                "currency_assumed_quote",
                f"{t}: no currency exposure and no holdings; assuming 100% {currency}"
                " (its quote currency)",
                ticker=t,
            )
    return out


def _resolve_as_of(as_of: date | None, portfolio: Portfolio) -> date:
    if as_of is not None:
        return as_of
    if portfolio.extraction_date is not None:
        return portfolio.extraction_date.date()
    return date.today()


def _ticker_maps(config: AppConfig) -> tuple[dict[str, str], dict[str, str]]:
    """``(isin_by_ticker, ticker_by_isin)`` for every configured instrument
    that has an explicit ticker. An instrument without one is not supported
    by this pipeline yet (no live OpenFIGI wiring): raises a clear error."""
    ticker_by_isin: dict[str, str] = {}
    for isin, cfg in config.instruments.items():
        if cfg.ticker is None:
            raise ValueError(
                f"{isin}: no ticker configured and none could be resolved from the ISIN;"
                " add `ticker:` to its instrument entry"
            )
        ticker_by_isin[isin] = cfg.ticker
    isin_by_ticker = {t: i for i, t in ticker_by_isin.items()}
    return isin_by_ticker, ticker_by_isin


def _build_sources(
    config: AppConfig,
    tickers: Sequence[str],
    isin_by_ticker: dict[str, str],
    as_of: date,
    diagnostics: Diagnostics,
) -> tuple[SeriesFetcher, Callable[[pd.Series, str, Interval], pd.Series]]:
    alternatives = {
        t: config.instruments[isin_by_ticker[t]].ticker_alternatives
        for t in tickers
        if config.instruments[isin_by_ticker[t]].ticker_alternatives
    }
    yahoo = YahooProvider(diagnostics=diagnostics, alternatives=alternatives)
    justetf = JustEtfProvider(diagnostics=diagnostics, today=as_of) if isin_by_ticker else None
    ecb = None
    if config.sources.fx_from_ecb:
        cache = Path(config.model.lookthrough.holdings_dir) / "eurusd.csv"
        ecb = EcbFxProvider(diagnostics=diagnostics, cache_file=cache)
        ecb.start()  # slow download: overlap it with the price fetches
    sources = config.sources.etf_price_sources if isin_by_ticker else ("yahoo",)
    fetcher = SeriesFetcher(
        sources=sources,
        yahoo=yahoo,
        justetf=justetf,
        isin_by_ticker=isin_by_ticker,
        spike_threshold=config.model.spike_threshold,
        diagnostics=diagnostics,
    )
    fx_cache: dict[str, pd.Series | None] = {}
    seen_currencies: set[str] = set()

    def to_eur(series: pd.Series, ticker: str, series_interval: Interval) -> pd.Series:
        if series_interval not in fx_cache:
            fx_cache[series_interval] = eurusd(series_interval, ecb, yahoo, diagnostics)
        fx = fx_cache[series_interval]
        result = fx_to_eur(
            series,
            ticker,
            fx,
            config.sources.ticker_currency_overrides,
            diagnostics,
            config.model.proxies_in_eur,
            seen_currencies,
        )
        assert result is not None  # to_eur never returns None for a non-None input
        return result

    return fetcher, to_eur


def _money_market_yields(
    config: AppConfig,
    fetcher: SeriesFetcher,
    cash_like: set[str],
    diagnostics: Diagnostics,
) -> dict[str, float]:
    """Measured yield of each money-market fund: one value shared by
    mean-variance, the frontier and the Monte Carlo."""
    model = config.model
    out: dict[str, float] = {}
    for ticker in sorted(cash_like):
        series = fetcher.get(ticker, period="1y", interval="1d")
        result = money_market_yield(series, model.money_market_window_days, model.risk_free_rate)
        out[ticker] = result.value
        emit = diagnostics.info if result.measured else diagnostics.warn
        emit(
            "money_market_yield" if result.measured else "money_market_yield_fallback",
            f"{ticker}: money-market yield {result.value:.2%}/year, {result.source}",
            ticker=ticker,
        )
    return out


def _last_close(
    fetcher: SeriesFetcher,
    ticker: str,
    to_eur: Callable[[pd.Series, str, Interval], pd.Series] | None = None,
) -> float | None:
    """The last close of ``ticker``, converted to euro when ``to_eur`` is given."""
    if not ticker:
        return None
    series = _daily_in_eur(fetcher, ticker, "max", to_eur)
    if series is None or len(series) == 0:
        series = _daily_in_eur(fetcher, ticker, "5d", to_eur)
    if series is None or len(series) == 0:
        return None
    return float(series.iloc[-1])


def _daily_in_eur(
    fetcher: SeriesFetcher,
    ticker: str,
    period: Period,
    to_eur: Callable[[pd.Series, str, Interval], pd.Series] | None,
) -> pd.Series | None:
    """Daily closes of ``ticker``, in euro when ``to_eur`` is given.

    A justETF series is already in euro: ``to_eur`` goes by the ticker's
    suffix, so it would convert one served by ISIN for a suffix-less ticker
    a second time.
    """
    found = fetcher.fetch(ticker, period=period, interval="1d")
    if found is None:
        return None
    series = found.series.copy()
    if to_eur is None or found.source == "justetf" or len(series) == 0:
        return series
    return to_eur(series, ticker, "1d")


def _reconcile_bonds(
    config: AppConfig,
    bond_vals: dict[str, float],
    as_of: date,
    default_vol: float,
) -> list[ReconciledBond]:
    out: list[ReconciledBond] = []
    settled = settlement_date(as_of)  # MOT prices settle T+2 (TARGET calendar)
    for bond_cfg in config.bonds:
        value = bond_vals.get(bond_cfg.isin)
        if value is None:
            continue
        ytm = yield_to_maturity(bond_cfg, value, settled)
        duration = bond_cfg.duration
        if duration is None:
            duration = modified_duration(bond_cfg, value, settled)
        vol = bond_cfg.annual_vol if bond_cfg.annual_vol is not None else default_vol
        out.append(
            ReconciledBond(
                isin=bond_cfg.isin,
                config=bond_cfg,
                market_value=value,
                ytm=ytm,
                modified_duration=duration,
                vol=vol,
            )
        )
    return out


def _resolve_views(
    config: AppConfig, ticker_by_isin: dict[str, str], diagnostics: Diagnostics
) -> list[ResolvedView]:
    views: list[ResolvedView] = []
    for v in config.views:
        asset_isin = config.resolve_key(v.asset)
        if asset_isin is None or asset_isin not in ticker_by_isin:
            continue
        asset = ticker_by_isin[asset_isin]
        if v.benchmark is None:
            views.append(
                ResolvedView(
                    assets=(asset,), expected_return=v.expected_return, confidence=v.confidence
                )
            )
            continue
        bench_isin = config.resolve_key(v.benchmark)
        if bench_isin is None or bench_isin not in ticker_by_isin:
            continue
        if bench_isin == asset_isin:
            # Long and short on one fund would read as a negative absolute view.
            diagnostics.warn(
                "bl_view_same_benchmark",
                f"View on {v.asset} ignored: its benchmark {v.benchmark} is the same fund",
                asset=v.asset,
                benchmark=v.benchmark,
            )
            continue
        views.append(
            ResolvedView(
                assets=(asset, ticker_by_isin[bench_isin]),
                expected_return=v.expected_return,
                confidence=v.confidence,
            )
        )
    return views


def _benchmark_ticker(
    config: AppConfig, benchmark_key: str | None, ticker_by_isin: dict[str, str]
) -> str | None:
    if benchmark_key is None:
        return None
    isin = config.resolve_key(benchmark_key)
    if isin is None or isin not in ticker_by_isin:
        return None
    return ticker_by_isin[isin]


def _weekly_log_returns(series: pd.Series | None, min_weeks: int = 2) -> pd.Series | None:
    if series is None or len(series) < min_weeks:
        return None
    r = cast(pd.Series, np.log(series / series.shift(1))).dropna()
    if len(r) == 0:
        return None
    r.index = pd.to_datetime(r.index).to_period("W")
    grouped: pd.Series = r.groupby(level=0).sum()
    return grouped


def _run_factors(
    config: AppConfig,
    fetcher: SeriesFetcher,
    tickers: Sequence[str],
    isin_by_ticker: dict[str, str],
    values: dict[str, float],
    cash_like: set[str],
) -> dict[str, float]:
    """Factor betas (legacy ``run_factor_exposure``): no EUR conversion: the
    legacy itself never converts these series."""
    factors_cfg = config.model.factors
    asset_returns: dict[str, pd.Series] = {}
    for t in tickers:
        r = _weekly_log_returns(fetcher.get(t, "3y", "1wk"), min_weeks=52)
        if r is None:
            proxy = config.instruments[isin_by_ticker[t]].proxy
            if proxy:
                r = _weekly_log_returns(fetcher.get(proxy, "3y", "1wk"), min_weeks=52)
        if r is not None:
            asset_returns[t] = r
    factor_returns = {
        name: series
        for name, proxy in factors_cfg.proxies.items()
        if (series := _weekly_log_returns(fetcher.get(proxy, "3y", "1wk"))) is not None
    }
    market_returns = _weekly_log_returns(fetcher.get(factors_cfg.market_proxy, "3y", "1wk"))
    if market_returns is None:
        return {}
    return factor_betas(asset_returns, factor_returns, market_returns, values, cash_like)


def _stress_candidates(
    ticker: str,
    fetcher: SeriesFetcher,
    to_eur: Callable[[pd.Series, str, Interval], pd.Series],
    proxy: str | None,
    fallback: str | None,
) -> list[tuple[str, pd.Series | None]]:
    candidates: list[tuple[str, pd.Series | None]] = [
        ("direct", _daily_in_eur(fetcher, ticker, "max", to_eur))
    ]
    for name in (proxy, fallback):
        if not name:
            continue
        raw = fetcher.get(name, period="max", interval="1d")
        eur = to_eur(raw, name, "1d") if raw is not None else None
        candidates.append((f"proxy:{name}", eur))
    return candidates


def _run_stress(
    config: AppConfig,
    fetcher: SeriesFetcher,
    to_eur: Callable[[pd.Series, str, Interval], pd.Series],
    tickers: Sequence[str],
    proxies: dict[str, str | None],
    fallbacks: dict[str, str | None],
    values: dict[str, float],
    bond_vals: dict[str, float],
    bonds: list[ReconciledBond],
    cash_like: set[str],
    diagnostics: Diagnostics,
    total_value: float,
) -> StressSection:
    stress_cfg = config.model.stress
    candidates = {
        t: _stress_candidates(t, fetcher, to_eur, proxies.get(t), fallbacks.get(t))
        for t in tickers
        if t not in cash_like
    }
    replay = historical_replay(tickers, candidates, stress_cfg.historical, cash_like)
    uncovered = uncovered_weights(replay, values)

    market_series = fetcher.get(stress_cfg.market_proxy, period="5y", interval="1wk")
    proxy_series = {
        t: fetcher.get(proxies.get(t) or t, period="5y", interval="1wk") for t in tickers
    }
    fallback_series: dict[str, pd.Series | None] = {}
    for t in tickers:
        fallback_name = fallbacks.get(t)
        if fallback_name:
            fallback_series[t] = fetcher.get(fallback_name, period="5y", interval="1wk")
    beta_fallback = {
        t: config.instruments[isin].beta_fallback for t, isin in _by_ticker(config).items()
    }
    betas = estimate_betas(
        tickers, market_series, proxy_series, fallback_series, beta_fallback, cash_like, diagnostics
    )

    factor_sensitivities: dict[str, FactorSensitivities] = {}
    for scenario in stress_cfg.parametric:
        if scenario.factor is None:
            continue
        factor_sensitivities[scenario.name] = estimate_factor_sensitivities(
            tickers,
            market_series,
            fetcher.get(scenario.factor.ticker, period="5y", interval="1wk"),
            proxy_series,
            fallback_series,
            cash_like,
            scenario.factor.ticker,
            diagnostics,
        )

    bond_durations = {b.isin: b.modified_duration for b in bonds}
    bond_names = {b.isin: b.config.name for b in bonds}
    historical = run_historical(
        stress_cfg.historical,
        replay,
        values,
        bond_vals,
        bond_durations,
        bond_names,
        total_value,
        stress_cfg.min_coverage,
    )
    parametric = run_parametric(
        stress_cfg.parametric,
        betas,
        values,
        bond_vals,
        bond_durations,
        bond_names,
        total_value,
        factor_sensitivities,
    )
    return StressSection(
        replay=replay,
        uncovered=uncovered,
        betas=betas,
        historical=historical,
        parametric=parametric,
        factor_sensitivities=factor_sensitivities,
    )


def _by_ticker(config: AppConfig) -> dict[str, str]:
    """ticker -> isin, for configured instruments with a ticker."""
    return {cfg.ticker: isin for isin, cfg in config.instruments.items() if cfg.ticker}


def _run_montecarlo(
    config: AppConfig,
    fetcher: SeriesFetcher,
    to_eur: Callable[[pd.Series, str, Interval], pd.Series],
    tickers: Sequence[str],
    proxies: dict[str, str | None],
    fallbacks: dict[str, str | None],
    values: dict[str, float],
    bond_vals: dict[str, float],
    fi_positions: list[FixedIncomePosition],
    equity_value: float,
    total_value: float,
    cash_yields: dict[str, float],
    as_of: date,
    diagnostics: Diagnostics,
) -> MonteCarloSection:
    mc = config.model.monte_carlo

    def fetch_monthly(ticker: str, period: Period, interval: Interval) -> pd.Series | None:
        del interval
        return fetcher.get(ticker, period=period, interval="1mo")

    panel, _sources = build_extended_panel(
        list(tickers),
        fetch_monthly,
        to_eur,
        proxies,
        fallbacks,
        interval="1mo",
        min_months_direct=config.model.min_months_direct,
        use_extension=config.model.proxy_extension,
        diagnostics=diagnostics,
    )
    if panel is None:
        raise RuntimeError("No monthly price history available for the Monte Carlo estimation")
    panel = panel[list(tickers)]

    params = estimate_parameters(
        panel,
        values,
        cash_like_yields=cash_yields,
        min_months=mc.min_months,
        mu_cap=mc.mu_cap,
        mu_floor=mc.mu_floor,
        mu_default=mc.mu_default,
        mu_discount=mc.mu_discount,
        as_of=as_of,
    )
    fixed_income_value = sum(bond_vals.values())
    _fi_total, fi_return, fi_vol = aggregate_fixed_income(fi_positions)

    common = {
        "horizon_years": mc.horizon_years,
        "steps_per_year": mc.steps_per_year,
    }
    traj_gbm = simulate_gbm(
        equity_value,
        fixed_income_value,
        params.mu_portfolio,
        params.sigma_portfolio,
        fi_return,
        fi_vol,
        mc.contribution,
        n_simulations=mc.n_simulations,
        seed=mc.seed,
        **common,
    )
    candidates = [
        to_eur(s, name, "1mo") if (s := fetcher.get(name, "max", "1mo")) is not None else None
        for name in mc.market_history_proxies
    ]
    market_rets = market_history(candidates, as_of=as_of)
    if market_rets is None:
        diagnostics.warn(
            "mc_bootstrap_portfolio_history",
            "No long market proxy: the bootstrap uses the portfolio's own common history.",
        )
    traj_bootstrap = simulate_bootstrap(
        equity_value,
        fixed_income_value,
        params.portfolio_returns,
        fi_return,
        fi_vol,
        mc.contribution,
        params.mu_portfolio,
        params.sigma_portfolio,
        market_rets,
        n_simulations=mc.n_simulations,
        block=mc.block,
        seed=mc.seed + 1,
        **common,
    )
    traj_multivariate = simulate_multivariate(
        equity_value,
        fixed_income_value,
        params,
        fi_return,
        fi_vol,
        mc.contribution,
        mc.rebalancing,
        n_simulations=mc.n_simulations_multivariate,
        seed=mc.seed + 2,
        **common,
    )
    n_steps = mc.horizon_years * mc.steps_per_year
    invested_capital = total_value + mc.contribution * n_steps
    # The total-minus-positions difference (accrued, CSV rounding) is kept
    # constant in every path, not treated as spendable cash (v4.10).
    residual = total_value - equity_value - fixed_income_value
    trajectories = {
        "gbm": traj_gbm + residual,
        "bootstrap": traj_bootstrap + residual,
        "multivariate": traj_multivariate + residual,
    }
    summaries = {
        method: summarise(traj, total_value, invested_capital, horizon_years=mc.horizon_years)
        for method, traj in trajectories.items()
    }
    return MonteCarloSection(
        parameters=params,
        invested_capital=invested_capital,
        trajectories=trajectories,
        summaries=summaries,
    )


def _ticker_for_key(config: AppConfig, key: str) -> str | None:
    isin = config.resolve_key(key)
    return config.ticker_of(isin) if isin else None


def _scenario_by_ticker(config: AppConfig, scenario: FrontierScenario) -> FrontierScenario:
    """Re-key a hand-written scenario (ISIN, ticker or bare ticker) by ticker;
    unknown keys are kept as they are so that the scenario is skipped."""

    def key(k: str) -> str:
        return _ticker_for_key(config, k) or k

    return FrontierScenario(
        name=scenario.name,
        sell={key(k): v for k, v in scenario.sell.items()},
        buy={key(k): v for k, v in scenario.buy.items()},
        new_money=scenario.new_money,
    )


def _run_tax_aware_mv(
    config: AppConfig,
    portfolio: Portfolio,
    weekly_10y: pd.DataFrame,
    freq_10y: int,
    bounds: dict[str, tuple[float, float]],
    values: dict[str, float],
    tickers: Sequence[str],
    isin_by_ticker: dict[str, str],
    cash_yields: dict[str, float],
    diagnostics: Diagnostics,
) -> TaxAwareSection | None:
    model = config.model
    isins = {t: isin_by_ticker[t] for t in tickers}
    gains = position_gains(portfolio, isins)
    rates = tax_rates(config, isins)
    total = sum(values[t] for t in tickers)
    w0 = {t: values[t] / total for t in tickers}
    horizon = model.mv_cost_horizon_years
    cost = {t: rates[t] * gains[t] / horizon for t in tickers}
    try:
        result = mean_variance.optimise_net_of_tax(
            weekly_10y,
            bounds,
            freq_10y,
            current_weights=w0,
            tax_cost=cost,
            risk_aversion=model.black_litterman.delta,
            risk_free_rate=model.risk_free_rate,
            long_term_return=model.long_term_return,
            shrink_historical=model.mu_shrink_historical,
            shrink_anchor=model.mu_shrink_anchor,
            mu_floor=model.mu_floor,
            mu_cap=model.mu_cap,
            mu_discount=model.mu_discount,
            cash_like_yields=cash_yields,
        )
    except Exception as exc:  # the legacy reports and carries on
        diagnostics.warn(
            "mv_net_of_tax_failed",
            f"Mean-variance net of tax not computed: {type(exc).__name__}: {exc}",
            exception=str(exc),
        )
        return None
    tax_due = sum(
        sale_tax(max(0.0, (w0[t] - result.weights[t]) * total), gains[t], rates[t]) for t in tickers
    )
    turnover = sum(abs(result.weights[t] - w0[t]) for t in tickers) / 2
    return TaxAwareSection(
        result=result,
        current_weights=w0,
        gain_per_euro=gains,
        tax_rate=rates,
        tax_due=tax_due,
        turnover=turnover,
    )


def _run_frontier(
    config: AppConfig,
    portfolio: Portfolio,
    weekly_10y: pd.DataFrame,
    freq_10y: int,
    bounds: dict[str, tuple[float, float]],
    values: dict[str, float],
    tickers: Sequence[str],
    isin_by_ticker: dict[str, str],
    cash_yields: dict[str, float],
    diagnostics: Diagnostics,
) -> FrontierSection:
    model = config.model
    mu, cov = frontier.parameters(
        weekly_10y,
        freq_10y,
        long_term_return=model.long_term_return,
        shrink_historical=model.mu_shrink_historical,
        shrink_anchor=model.mu_shrink_anchor,
        floor=model.mu_floor,
        cap=model.mu_cap,
        discount=model.mu_discount,
        cash_like_yields=cash_yields,
    )
    total = sum(values[t] for t in tickers)
    current_weights = np.array([values[t] / total for t in tickers])
    current = frontier.portfolio_metrics(current_weights, mu, cov, model.risk_free_rate)
    bounds_list = [bounds[t] for t in tickers]
    points = frontier.optimal_points(mu, cov, bounds_list, model.risk_free_rate)

    isins = {t: isin_by_ticker[t] for t in tickers}
    gains = position_gains(portfolio, isins)
    rates = tax_rates(config, isins)
    core = [t for k in config.scenarios.core if (t := _ticker_for_key(config, k)) is not None]
    cash_like_tickers = {t for t in tickers if config.instruments[isin_by_ticker[t]].cash_like}
    scenarios = frontier.generate_scenarios(values, core, cash_like_tickers)
    scenarios += [_scenario_by_ticker(config, sc) for sc in config.scenarios.frontier]

    scenario_results: list[ScenarioResult] = []
    for scenario in scenarios:
        new_values, info = frontier.apply_scenario(scenario, values)
        if new_values is None:
            scenario_results.append(ScenarioResult(scenario.name, None, info))
            continue
        new_total = sum(new_values[t] for t in tickers)
        w = np.array([new_values[t] / new_total for t in tickers])
        metrics = frontier.portfolio_metrics(w, mu, cov, model.risk_free_rate)
        tax = sum(
            sale_tax(values[t] - new_values[t], gains[t], rates[t])
            for t in tickers
            if new_values[t] < values[t] - 0.01
        )
        out_of_bounds = frontier.bound_violations(tickers, w, bounds)
        scenario_results.append(
            ScenarioResult(
                scenario.name,
                metrics,
                info,
                tax=tax,
                out_of_bounds=tuple(out_of_bounds),
                delta_sharpe=metrics[2] - current[2],
            )
        )
    diagnostics.info(
        "frontier_scenarios_gross",
        "Scenario Sharpe ratios are gross of tax; out-of-bounds scenarios are free"
        " comparisons, excluded from the constrained optimum.",
    )

    return FrontierSection(
        mu=mu, cov=cov, current=current, points=points, scenarios=scenario_results
    )
