"""One function per report section: analysis results in, document blocks out.

Every function takes the finished :class:`~portfolio_xray.pipeline.PortfolioAnalysis`,
the configuration and a translator, and returns a :class:`~.model.Section`
whose texts are final (translated, formatted). Diagnostics attached to a result
become callouts at the top of its section.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import pandas as pd

from portfolio_xray.config.models import AppConfig
from portfolio_xray.diagnostics import Diagnostic, Diagnostics
from portfolio_xray.lookthrough.aggregate import by_country, by_sector, match_group
from portfolio_xray.models.blend import BlendResult
from portfolio_xray.portfolio.infer import BOND_NOTES
from portfolio_xray.report import charts, rules
from portfolio_xray.report.i18n import Translator
from portfolio_xray.report.metrics import Metrics, from_analysis
from portfolio_xray.report.model import (
    Block,
    Bullets,
    Callout,
    Column,
    Heading,
    Paragraph,
    Preformatted,
    Section,
    table,
)
from portfolio_xray.risk.stress import by_loss

if TYPE_CHECKING:
    from portfolio_xray.pipeline import LookthroughSection, PortfolioAnalysis

__all__ = [
    "black_litterman",
    "concentration",
    "conclusions",
    "currency",
    "efficient_frontier",
    "factors",
    "monte_carlo",
    "risk",
    "stress",
]

INERT_SHIFT = 0.05


# --------------------------------------------------------------------- helpers
def _pct(value: float | None, digits: int = 1) -> str:
    return "" if value is None or math.isnan(value) else f"{value:.{digits}%}"


def _signed(value: float | None, digits: int = 1) -> str:
    return "" if value is None or math.isnan(value) else f"{value:+.{digits}%}"


def _num(value: float | None, digits: int = 2) -> str:
    return "" if value is None or math.isnan(value) else f"{value:,.{digits}f}"


def _right(label: str) -> Column:
    return Column(label, "right")


def _callouts(t: Translator, *groups: Iterable[Diagnostic]) -> list[Block]:
    """Diagnostics as callouts: warnings as warnings, the rest as information."""
    return [
        Callout(t.diagnostic(d), "warning" if d.severity != "info" else "info")
        for group in groups
        for d in group
    ]


def _section(
    key: str, t: Translator, blocks: Iterable[Block], *, i18n: str | None = None
) -> Section:
    name = i18n or key
    return Section(
        key,
        t(f"sections.{name}.title"),
        tuple(blocks),
        summary=t(f"sections.{name}.summary"),
    )


# ------------------------------------------------------------- Black-Litterman
def black_litterman(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.black_litterman."
    mv, bl = a.mean_variance, a.black_litterman
    blocks: list[Block] = _callouts(t, mv.diagnostics, bl.diagnostics)

    sleeve = sum(a.values.values())
    if a.bonds:
        fixed = sum(b.market_value for b in a.bonds)
        blocks.append(
            Paragraph(
                t(
                    p + "split",
                    total=f"{sleeve + fixed:,.0f}",
                    funds=f"{sleeve:,.0f}",
                    funds_share=_pct(sleeve / (sleeve + fixed)),
                    bonds=f"{fixed:,.0f}",
                    bonds_share=_pct(fixed / (sleeve + fixed)),
                )
            )
        )
    rows = [
        [
            ticker,
            _pct(a.values[ticker] / sleeve if sleeve else 0.0),
            _pct(mv.weights.get(ticker, 0.0)),
            _pct(bl.weights.get(ticker, 0.0)),
        ]
        for ticker in a.tickers
    ]
    rows.append(
        [
            t("common.total"),
            "100.0%",
            _pct(sum(mv.weights.values())),
            _pct(sum(bl.weights.values())),
        ]
    )
    blocks.append(
        table(
            [
                t("common.ticker"),
                _right(t("common.current")),
                _right(t(p + "mean_variance")),
                _right(t(p + "black_litterman")),
            ],
            rows,
            total=[len(rows) - 1],
            title=t(p + "allocation_title"),
        )
    )

    performance = [
        [t(p + "mean_variance"), *_performance(a.mean_variance_blend)],
        [t(p + "black_litterman"), *_performance(a.black_litterman_blend)],
    ]
    taxed = a.mean_variance_net_of_tax
    if taxed is not None:
        performance.append(
            [
                t(p + "net_of_tax"),
                _pct(taxed.result.expected_return, 2),
                _pct(taxed.result.expected_vol, 2),
                _num(taxed.result.sharpe),
            ]
        )
    blocks.append(
        table(
            [
                "",
                _right(t("common.return")),
                _right(t("common.volatility")),
                _right(t("common.sharpe")),
            ],
            performance,
            title=t(p + "performance_title"),
        )
    )
    if taxed is not None:
        blocks.append(
            Paragraph(
                t(p + "tax_note", tax=f"{taxed.tax_due:,.0f}", turnover=_pct(taxed.turnover, 0))
            )
        )
    blocks.append(
        Paragraph(t(p + "methods", mv=mv.method, bl=bl.method, prior=bl.prior_description))
    )

    if bl.view_diagnostics:
        views = bl.view_diagnostics
        blocks.append(
            table(
                [
                    t(p + "view"),
                    _right(t(p + "prior")),
                    _right(t(p + "posterior")),
                    _right(t(p + "target")),
                    _right(t(p + "shift")),
                ],
                [
                    [
                        d.view.label,
                        _pct(d.prior, 2),
                        _pct(d.post, 2),
                        _pct(d.q, 2),
                        _pct(d.shift, 0),
                    ]
                    for d in views
                ],
                highlight=[
                    i
                    for i, d in enumerate(views)
                    if not math.isnan(d.shift) and abs(d.shift) < INERT_SHIFT
                ],
                title=t(p + "views_title"),
                note=t(p + "views_note"),
            )
        )

    if a.bonds:
        blocks += _callouts(t, [d for d in a.diagnostics if d.code in BOND_NOTES])
        bonds = sorted(a.bonds, key=lambda b: -b.market_value)
        total = sum(b.market_value for b in bonds)
        rows = [
            [
                b.config.name,
                b.config.maturity.isoformat(),
                f"{b.market_value:,.0f}",
                _pct(b.ytm, 2),
                _num(b.modified_duration),
                _pct(b.vol, 1),
            ]
            for b in bonds
        ]
        rows.append([t("common.total"), "", f"{total:,.0f}", "", "", ""])
        blocks.append(
            table(
                [
                    t("common.name"),
                    t(p + "maturity"),
                    _right(t(p + "value")),
                    _right(t(p + "ytm")),
                    _right(t(p + "duration")),
                    _right(t("common.volatility")),
                ],
                rows,
                total=[len(rows) - 1],
                title=t(p + "fixed_income_title"),
            )
        )
    return _section("black-litterman", t, blocks, i18n="black_litterman")


def _performance(blend: BlendResult) -> list[str]:
    return [
        _pct(blend.expected_return, 2),
        _pct(blend.expected_vol, 2),
        _num(blend.sharpe),
    ]


# -------------------------------------------------------------------- frontier
def efficient_frontier(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.frontier."
    f = a.frontier
    points = f.points
    blocks: list[Block] = _callouts(t, points.diagnostics)

    ret, vol, sharpe = f.current
    rows = [[t(p + "current"), _pct(ret, 2), _pct(vol, 2), _num(sharpe)]]
    for label, point in ((p + "max_sharpe", points.max_sharpe), (p + "min_vol", points.min_vol)):
        if point is not None:
            rows.append([t(label), _pct(point.ret, 2), _pct(point.vol, 2), _num(point.sharpe)])
    blocks.append(
        table(
            [
                "",
                _right(t("common.return")),
                _right(t("common.volatility")),
                _right(t("common.sharpe")),
            ],
            rows,
            title=t(p + "points_title"),
        )
    )

    if points.max_sharpe is not None and points.min_vol is not None:
        sleeve = sum(a.values.values())
        blocks.append(
            table(
                [
                    t("common.ticker"),
                    _right(t("common.current")),
                    _right(t(p + "max_sharpe")),
                    _right(t(p + "min_vol")),
                ],
                [
                    [
                        ticker,
                        _pct(a.values[ticker] / sleeve if sleeve else 0.0),
                        _pct(points.max_sharpe.weights.get(ticker, 0.0)),
                        _pct(points.min_vol.weights.get(ticker, 0.0)),
                    ]
                    for ticker in a.tickers
                ],
                title=t(p + "weights_title"),
            )
        )

    if f.scenarios:
        rows = []
        for s in f.scenarios:
            if s.metrics is None:
                rows.append([s.name, "", "", "", "", "", f"{t(p + 'skipped')}: {s.info}"])
                continue
            r, v, sh = s.metrics
            note = s.info
            if s.out_of_bounds:
                note += f" ({t(p + 'out_of_bounds', tickers=', '.join(s.out_of_bounds))})"
            rows.append(
                [
                    s.name,
                    _pct(r, 2),
                    _pct(v, 2),
                    _num(sh),
                    f"{s.delta_sharpe:+.2f}" if s.delta_sharpe is not None else "",
                    f"{s.tax:,.0f}" if s.tax else "",
                    note,
                ]
            )
        blocks.append(
            table(
                [
                    t("common.scenario"),
                    _right(t("common.return")),
                    _right(t("common.volatility")),
                    _right(t("common.sharpe")),
                    _right(t(p + "delta_sharpe")),
                    _right(t(p + "tax")),
                    t(p + "note"),
                ],
                rows,
                title=t(p + "scenarios_title"),
                note=t(p + "scenarios_note"),
            )
        )

    blocks.append(
        charts.efficient_frontier(
            f.mu,
            f.cov,
            (ret, vol),
            points,
            config.model.risk_free_rate,
            t,
            n_portfolios=config.model.frontier.n_portfolios,
            seed=config.model.frontier.seed,
        )
    )
    return _section("frontier", t, blocks)


# ------------------------------------------------------------------------ risk
def risk(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.risk."
    th = config.model.thresholds
    blocks: list[Block] = []
    d = a.risk_decomposition

    blocks.append(
        table(
            [
                t("common.ticker"),
                _right(t(p + "capital")),
                _right(t(p + "standalone")),
                _right(t(p + "mctr")),
                _right(t(p + "risk")),
                _right(t(p + "ratio")),
            ],
            [
                [
                    str(r["Ticker"]),
                    _pct(r["Weight"]),
                    _pct(r["Standalone_vol"]),
                    _pct(r["MCTR"], 2),
                    _pct(r["Risk_share"]),
                    _num(r["Ratio"]),
                ]
                for _, r in d.iterrows()
            ],
            highlight=[i for i, ratio in enumerate(d["Ratio"]) if ratio >= th.ratio_amplify],
            title=t(p + "contributions_title"),
        )
    )
    blocks.append(
        Paragraph(
            t(
                p + "totals",
                vol=_pct(a.portfolio_vol),
                enb=f"{a.diversification['enb']:.1f}",
                n=f"{a.diversification['n_asset']:.0f}",
                ratio=_num(a.diversification["div_ratio"]),
                total=_pct(a.bond_effect.total_vol),
            )
        )
    )

    dd = a.drawdown_by_asset
    portfolio = a.drawdown_portfolio
    rows = [
        [
            str(r["Ticker"]),
            _pct(r["max_dd"]),
            _pct(r["current_dd"]),
            _pct(r["total_return"], 0),
            _num(r["recovery_factor"]),
        ]
        for _, r in dd.iterrows()
    ]
    rows.append(
        [
            t(p + "portfolio"),
            _pct(portfolio.max_dd),
            _pct(portfolio.current_dd),
            _pct(portfolio.total_return, 0),
            _num(portfolio.recovery_factor),
        ]
    )
    blocks.append(
        table(
            [
                t("common.ticker"),
                _right(t(p + "max_dd")),
                _right(t(p + "current_dd")),
                _right(t(p + "total_return")),
                _right(t(p + "recovery")),
            ],
            rows,
            total=[len(rows) - 1],
            title=t(p + "drawdown_title"),
        )
    )

    rolling_rows, missing = [], []
    for months, window in a.rolling.items():
        if window is None:
            missing.append(t(p + "rolling_missing", m=months))
            continue
        rolling_rows.append(
            [
                t(p + "months", m=months),
                _pct(window.last_return),
                _pct(window.mean_return),
                _pct(window.last_vol),
                _pct(window.mean_vol),
                _num(window.last_sharpe),
                _num(window.mean_sharpe),
            ]
        )
    if rolling_rows:
        blocks.append(
            table(
                [
                    t(p + "window"),
                    *[
                        _right(t(p + k))
                        for k in (
                            "return_last",
                            "return_mean",
                            "vol_last",
                            "vol_mean",
                            "sharpe_last",
                            "sharpe_mean",
                        )
                    ],
                ],
                rolling_rows,
                title=t(p + "rolling_title"),
            )
        )
    blocks += [Callout(text, "info") for text in missing]

    blocks.append(
        charts.risk_contributions(
            list(d["Ticker"]), list(d["Weight"]), list(d["Risk_share"]), a.portfolio_vol, t
        )
    )
    blocks.append(charts.underwater(a.portfolio_value, t(p + "portfolio"), t))
    return _section("risk", t, blocks)


# ---------------------------------------------------------------------- stress
def stress(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.stress."
    s = a.stress
    blocks: list[Block] = []
    unknown = {r.name for r in s.historical if r.loss_pct is None}
    for name, (tickers, share) in s.uncovered.items():
        key = "uncovered_unknown" if name in unknown else "uncovered"
        blocks.append(
            Callout(
                t(p + key, name=name, share=_pct(share, 0), tickers=", ".join(tickers)),
                "warning",
            )
        )

    results = by_loss([*s.historical, *s.parametric])
    blocks.append(
        table(
            [
                t("common.scenario"),
                t("common.type"),
                _right(t(p + "loss_pct")),
                _right(t(p + "loss_eur")),
                _right(t(p + "after")),
            ],
            [
                [
                    r.name,
                    t(f"rules.kind.{r.kind}"),
                    _signed(r.loss_pct) or t("common.na"),
                    _num(r.loss_amount, 0) or t("common.na"),
                    _num(r.value_after, 0) or t("common.na"),
                ]
                for r in results
            ],
            title=t(p + "results_title"),
        )
    )

    if s.replay:
        scenarios = list(s.replay)
        blocks.append(
            table(
                [t("common.ticker"), *[_right(name) for name in scenarios]],
                [
                    [
                        ticker,
                        *[
                            _signed(s.replay[name][ticker][0]) or t("common.na")
                            for name in scenarios
                        ],
                    ]
                    for ticker in a.tickers
                ],
                title=t(p + "replay_title"),
                note=t(p + "replay_note"),
            )
        )
    if s.betas:
        blocks.append(
            table(
                [t("common.ticker"), _right(t(p + "beta"))],
                [[ticker, _num(beta)] for ticker, beta in s.betas.items()],
                title=t(p + "betas_title"),
            )
        )
    return _section("stress", t, blocks)


# ----------------------------------------------------------------- Monte Carlo
def monte_carlo(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.monte_carlo."
    mc, cfg = a.monte_carlo, config.model.monte_carlo
    blocks: list[Block] = _callouts(t, mc.parameters.diagnostics)
    rebalancing = t(p + f"rebalancing.{cfg.rebalancing or 'none'}")
    blocks.append(
        Paragraph(
            t(
                p + "parameters",
                years=cfg.horizon_years,
                steps=cfg.steps_per_year,
                n=f"{cfg.n_simulations:,}",
                capital=f"{mc.invested_capital:,.0f}",
                rebalancing=rebalancing,
            )
        )
    )

    methods = list(mc.summaries)
    percentiles = (5, 25, 50, 75, 95)
    rows = []
    for method in methods:
        summary = mc.summaries[method]
        rows.append(
            [
                t(p + f"method.{method}"),
                *[f"{summary.percentiles[q]:,.0f}" for q in percentiles],
                _pct(summary.cagr),
                f"{summary.cvar5:,.0f}",
                _pct(summary.prob_below_capital),
                _pct(summary.prob_doubling),
            ]
        )
    blocks.append(
        table(
            [
                t("common.type"),
                *[_right(f"P{q}") for q in percentiles],
                _right(t(p + "cagr")),
                _right(t(p + "cvar")),
                _right(t(p + "below")),
                _right(t(p + "doubling")),
            ],
            rows,
            title=t(p + "results_title"),
            note=t(p + "note"),
        )
    )
    for method in methods:
        blocks.append(
            charts.montecarlo_fan(
                mc.trajectories[method],
                a.total_value,
                t(p + f"method.{method}"),
                cfg.horizon_years,
                cfg.steps_per_year,
                t,
                key=f"monte-carlo-{method}",
            )
        )
    return _section("monte-carlo", t, blocks, i18n="monte_carlo")


# -------------------------------------------------------------------- currency
def currency(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.currency."
    exposure = {k: v for k, v in a.currency_exposure.items() if abs(v) > 0.5}
    ordered = sorted(exposure.items(), key=lambda kv: -kv[1])
    mapped = sum(exposure.values())
    rows = [[k, _num(v, 0), _pct(v / a.total_value)] for k, v in ordered]
    rows.append([t("common.total"), _num(mapped, 0), _pct(mapped / a.total_value)])
    metrics = a.currency_metrics
    blocks: list[Block] = [
        table(
            [t(p + "currency"), _right(t("common.value_eur")), _right(t(p + "share"))],
            rows,
            total=[len(rows) - 1],
            title=t(p + "table_title"),
        ),
        Paragraph(
            t(
                p + "reading",
                usd=_pct(metrics.get("usd_pct")),
                eur=_pct(metrics.get("eur_pct")),
            )
        ),
        Callout(t(p + "note"), "info"),
        charts.currency_bars(exposure, a.total_value, t),
    ]
    return _section("currency", t, blocks)


# --------------------------------------------------------------------- factors
def factors(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.factors."
    betas = a.factor_beta
    blocks: list[Block] = []
    if not betas:
        blocks.append(Callout(t(p + "none"), "warning"))
        return _section("factors", t, blocks)
    blocks.append(
        table(
            [t(p + "factor"), _right(t(p + "beta"))],
            [[name, f"{beta:+.3f}"] for name, beta in betas.items()],
            title=t(p + "table_title"),
        )
    )
    dominant = max(betas, key=lambda k: abs(betas[k]))
    blocks.append(Paragraph(t(p + "reading", factor=dominant, beta=f"{betas[dominant]:+.2f}")))
    blocks.append(Callout(t(p + "note"), "info"))
    blocks.append(charts.factor_bars(betas, t))
    return _section("factors", t, blocks)


# --------------------------------------------------------------- concentration
def concentration(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.concentration."
    blocks: list[Block] = [charts.fund_pie(a.values, t)]
    lt = a.lookthrough
    m = from_analysis(a, config)
    blocks.append(
        table(
            [t(p + "indicator"), _right(t("common.value"))],
            [
                [t(p + "hhi_funds"), f"{m.hhi_funds:.4f}" if m.hhi_funds is not None else ""],
                [
                    t(p + "enb_funds"),
                    t(p + "enb_of", enb=_num(m.enb_funds), n=len(a.tickers))
                    if m.enb_funds is not None
                    else "",
                ],
            ],
            title=t(p + "funds_title"),
        )
    )
    related = Diagnostics(
        d for d in a.diagnostics if d.code.startswith(("holdings_", "lookthrough_"))
    )
    blocks += _callouts(t, related)
    if lt is None:
        blocks.append(Callout(t(p + "unavailable"), "warning"))
        return _section("concentration", t, blocks)
    blocks += _lookthrough_blocks(a, lt, m, config, t)
    return _section("concentration", t, blocks)


def _lookthrough_blocks(
    a: PortfolioAnalysis,
    lt: LookthroughSection,
    m: Metrics,
    config: AppConfig,
    t: Translator,
) -> list[Block]:
    p = "sections.concentration."
    cfg = config.model.lookthrough
    c = lt.concentration
    blocks: list[Block] = []

    cov = lt.coverage
    blocks.append(
        table(
            [
                t("common.fund"),
                _right(t("common.value_eur")),
                t(p + "source"),
                _right(t(p + "covered")),
                _right(t(p + "holdings")),
                t(p + "note"),
            ],
            [
                [
                    r["fund"],
                    _num(float(r["value"]), 0),
                    r["source"],
                    _pct(float(r["covered"]), 0),
                    int(r["count"]),
                    r["note"],
                ]
                for r in cov.to_dict("records")
            ],
            title=t(p + "coverage_title"),
            note=t(p + "coverage_note", covered=_pct(lt.coverage_summary.fraction, 0)),
        )
    )

    group = cfg.highlight_group.name
    rows: list[list[str]] = [
        [t(p + "hhi_companies"), f"{c.hhi_companies:.4f}"],
        [t(p + "enb_companies"), _num(c.effective_companies, 0)],
        [t(p + "n_companies"), f"{c.n_companies:,}"],
        *([t(p + "top_n", n=n), _pct(share)] for n, share in c.top_shares.items()),
        [t(p + "group_portfolio", group=group), _pct(c.highlight_portfolio)],
        [t(p + "group_equity", group=group), _pct(c.highlight_equity)],
    ]
    if c.highlight_benchmark is not None:
        rows.append([t(p + "group_benchmark", group=group), _pct(c.highlight_benchmark)])
    blocks.append(
        table(
            [t(p + "indicator"), _right(t("common.value"))],
            rows,
            title=t(p + "companies_title"),
        )
    )

    companies = lt.companies
    if len(companies):
        top = companies.head(cfg.top_chart)
        highlighted = [
            name for name in top["company"] if match_group(name, cfg.highlight_group.patterns)
        ]
        blocks.append(
            table(
                [
                    t(p + "company"),
                    t(p + "country"),
                    t(p + "sector"),
                    _right(t("common.value_eur")),
                    _right(t(p + "share")),
                    t(p + "held_by"),
                ],
                [
                    [
                        r["company"],
                        t.country(str(r["country"])),
                        t.sector(str(r["sector"])),
                        _num(float(r["value"]), 0),
                        _pct(float(r["value"]) / a.total_value, 2),
                        r["funds"],
                    ]
                    for r in top.to_dict("records")
                ],
                highlight=[i for i, name in enumerate(top["company"]) if name in highlighted],
                title=t(p + "top_title", n=len(top)),
                note=t(p + "top_note", group=group),
            )
        )
        blocks.append(
            charts.top_companies(companies, a.total_value, cfg.top_chart, highlighted, group, t)
        )

    equity = float(lt.rows["value_eur"].sum())
    for key, label, series, translate in (
        ("countries", "country", by_country(lt.rows), t.country),
        ("sectors", "sector", by_sector(lt.rows), t.sector),
    ):
        title, axis = f"{key}_title", f"{key}_axis"
        if not len(series) or not equity:
            continue
        raw = series / equity * 100
        shares = pd.Series(raw.to_numpy(), index=[translate(str(n)) for n in raw.index])
        shares = shares.groupby(level=0).sum()
        blocks.append(
            table(
                [t(p + label), _right(t(p + "equity_share"))],
                [
                    [str(k), f"{v:.1f}%"]
                    for k, v in shares.sort_values(ascending=False).head(15).items()
                ],
                title=t(p + title),
            )
        )
        blocks.append(
            charts.breakdown_bars(shares, 15, t(p + title), t(p + axis), t, key=f"breakdown-{key}")
        )

    if len(lt.pairs):
        blocks += _overlap_blocks(a, lt, m, config, t)
    return blocks


def _overlap_blocks(
    a: PortfolioAnalysis,
    lt: LookthroughSection,
    m: Metrics,
    config: AppConfig,
    t: Translator,
) -> list[Block]:
    p = "sections.concentration."
    pairs = lt.pairs
    blocks: list[Block] = [Heading(t(p + "overlap_heading"), 2)]
    if lt.overlap is not None:
        o = lt.overlap
        blocks.append(
            Paragraph(
                t(
                    p + "overlap_summary",
                    n_multi=o.n_multi,
                    n=o.n_companies,
                    share=_pct(o.multi_share),
                    double=_num(o.double_eur, 0),
                )
            )
        )
    blocks.append(
        table(
            [
                t(p + "pair"),
                _right(t(p + "shared_eur")),
                _right(t(p + "share_a")),
                _right(t(p + "share_b")),
                _right(t(p + "weight_overlap")),
                _right(t(p + "common_companies")),
            ],
            [
                [
                    f"{str(r['fund_a']).split('.')[0]} / {str(r['fund_b']).split('.')[0]}",
                    _num(float(r["shared_eur"]), 0),
                    _pct(float(r["share_a"]), 0),
                    _pct(float(r["share_b"]), 0),
                    _pct(float(r["weight_overlap"]), 0),
                    int(r["n_common"]),
                ]
                for r in pairs.to_dict("records")
            ],
            title=t(p + "pairs_title"),
            note=t(p + "pairs_note"),
        )
    )
    blocks.append(charts.overlap_matrix(pairs, t))
    partial = tuple(str(f) for f in lt.coverage.loc[lt.coverage["covered"] < 0.999, "fund"])
    blocks += charts.venn_pages(
        pairs,
        lt.venn,
        charts.fund_colours(a.values),
        t,
        per_page=config.model.overlap.venn_per_page,
        partial=partial,
    )
    return blocks


# ----------------------------------------------------------------- conclusions
def conclusions(a: PortfolioAnalysis, config: AppConfig, t: Translator) -> Section:
    p = "sections.conclusions."
    m = from_analysis(a, config)
    findings = rules.evaluate(m, config.model.thresholds, t)

    def pct(v: float | None) -> str:
        return t("common.na") if v is None else f"{v:.1%}"

    def num(v: float | None) -> str:
        return t("common.na") if v is None else f"{v:.2f}"

    def eur(v: float | None) -> str:
        return t("common.na") if v is None else f"EUR {v:,.0f}"

    group = m.highlight_group
    indicators: list[tuple[str, str] | str] = [
        t(
            p + "group_mv",
            years=config.model.history_years,
            rf=f"{config.model.risk_free_rate:.1%}",
        ),
        (t(p + "mv_return"), pct(m.mv_return)),
        (t(p + "mv_vol"), pct(m.mv_vol)),
        (t(p + "mv_sharpe"), num(m.mv_sharpe)),
        t(p + "group_current"),
        (t(p + "current_sharpe"), num(m.current_sharpe)),
        (t(p + "total_vol"), pct(m.total_vol)),
        (t(p + "sleeve_vol"), pct(m.sleeve_vol)),
        t(p + "group_projection"),
        (t(p + "mc_cagr", years=m.mc_horizon_years), pct(m.mc_cagr)),
        (t(p + "mc_cvar5"), eur(m.mc_cvar5)),
        (t(p + "max_dd", since=m.max_dd_from or "?"), pct(m.max_dd)),
        t(p + "group_diversification"),
        (t(p + "enb"), num(m.enb)),
        (t(p + "usd"), pct(m.usd_share)),
    ]
    if group:
        indicators += [
            (t(p + "group_portfolio", group=group), pct(m.highlight_portfolio)),
            (t(p + "group_equity", group=group), pct(m.highlight_equity)),
            (t(p + "group_benchmark", group=group), pct(m.highlight_benchmark)),
        ]
    lines: list[str] = []
    for item in indicators:
        if isinstance(item, str):
            lines += ["", item]
        else:
            lines.append(f"  {item[0]:<34}{item[1]:>14}")

    blocks: list[Block] = [
        Heading(t(p + "indicators"), 2),
        Paragraph(t(p + "indicators_note")),
        Preformatted("\n".join(lines).strip("\n")),
        Heading(t(p + "strengths"), 2),
        Bullets(tuple(f.text for f in findings.strengths)),
        Heading(t(p + "issues"), 2),
        Bullets(tuple(f.text for f in findings.issues) or (t("rules.no_issues"),)),
        Heading(t(p + "notes"), 2),
        Bullets(tuple(f.text for f in findings.notes)),
        Callout(t(p + "footer"), "info"),
    ]
    return _section("conclusions", t, blocks)
