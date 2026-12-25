"""Reading the numbers: a rules engine that turns :class:`~.metrics.Metrics`
into strengths, issues and notes.

Each rule is a condition on the metrics and the configured thresholds, plus
the parameters of its message; the message itself lives in the locale files
(``rules.<key>``). A rule whose numbers are missing does not apply, and one
that fails never blocks the others.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from portfolio_xray.config.models import ThresholdsConfig
from portfolio_xray.report.i18n import Translator
from portfolio_xray.report.metrics import Metrics

_log = logging.getLogger(__name__)

__all__ = ["RULES", "Finding", "Findings", "Rule", "evaluate"]

Severity = Literal["strength", "issue", "note"]
Params = Mapping[str, object]


@dataclass(frozen=True)
class Rule:
    key: str
    """Names the message (``rules.<key>``) and identifies the rule in tests."""
    severity: Severity
    applies: Callable[[Metrics, ThresholdsConfig], bool]
    params: Callable[[Metrics, ThresholdsConfig, Translator], Params] = lambda m, th, t: {}


@dataclass(frozen=True)
class Finding:
    key: str
    severity: Severity
    text: str


@dataclass(frozen=True)
class Findings:
    strengths: tuple[Finding, ...]
    issues: tuple[Finding, ...]
    notes: tuple[Finding, ...]

    def rule_keys(self) -> list[str]:
        return [f.key for f in (*self.strengths, *self.issues, *self.notes)]


def _pct(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else f"{value:.{digits}%}"


def _eur(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _window(m: Metrics, t: Translator) -> str:
    """Whether the drawdown window reaches back to the 2008 crisis."""
    start = int(m.max_dd_from[:4]) if m.max_dd_from else None
    covered = start is not None and start <= 2007
    return t("rules.window_covers_2008" if covered else "rules.window_misses_2008")


def _highlight_overweight(m: Metrics, th: ThresholdsConfig) -> bool:
    if m.highlight_equity is None:
        return False
    if m.highlight_benchmark is not None:
        return m.highlight_equity > m.highlight_benchmark + th.highlight_overweight
    return m.highlight_portfolio is not None and m.highlight_portfolio > th.highlight_high


def _gap(m: Metrics) -> float | None:
    if m.current_sharpe is None or m.max_sharpe is None:
        return None
    return m.max_sharpe - m.current_sharpe


def _top_factor(m: Metrics) -> tuple[str, float]:
    name = max(m.factor_beta, key=lambda k: abs(m.factor_beta[k]))
    return name, m.factor_beta[name]


RULES: tuple[Rule, ...] = (
    # --- diversification and risk concentration
    Rule(
        "enb_low",
        "issue",
        lambda m, th: bool(
            m.enb is not None and m.n_assets and m.enb < m.n_assets * th.enb_fraction
        ),
        lambda m, th, t: {
            "enb": f"{m.enb:.1f}",
            "n": m.n_assets,
            "ticker": m.top_risk_ticker or "?",
            "share": _pct(m.top_risk_share),
        },
    ),
    Rule(
        "enb_ok",
        "strength",
        lambda m, th: bool(
            m.enb is not None and m.n_assets and m.enb >= m.n_assets * th.enb_fraction
        ),
        lambda m, th, t: {"enb": f"{m.enb:.1f}", "n": m.n_assets},
    ),
    Rule(
        "bonds_contain_vol",
        "strength",
        lambda m, th: (
            m.total_vol is not None and m.sleeve_vol is not None and m.total_vol < m.sleeve_vol
        ),
        lambda m, th, t: {"total": _pct(m.total_vol, 1), "sleeve": _pct(m.sleeve_vol, 1)},
    ),
    Rule(
        "risk_amplifiers",
        "issue",
        lambda m, th: bool(m.risk_amplifiers),
        lambda m, th, t: {
            "ratio": f"{th.ratio_amplify:.1f}",
            "tickers": ", ".join(m.risk_amplifiers),
        },
    ),
    # --- highlight group, overlap, currency, geography
    Rule(
        "highlight_overweight",
        "issue",
        _highlight_overweight,
        lambda m, th, t: {
            "group": m.highlight_group,
            "equity": _pct(m.highlight_equity),
            "versus": (
                t("rules.versus_market", bench=_pct(m.highlight_benchmark))
                if m.highlight_benchmark is not None
                else t("rules.no_benchmark")
            ),
        },
    ),
    Rule(
        "highlight_in_line",
        "note",
        lambda m, th: (
            m.highlight_equity is not None
            and m.highlight_benchmark is not None
            and m.highlight_equity <= m.highlight_benchmark + th.highlight_overweight
        ),
        lambda m, th, t: {
            "group": m.highlight_group,
            "equity": _pct(m.highlight_equity),
            "portfolio": _pct(m.highlight_portfolio),
            "bench": _pct(m.highlight_benchmark),
            "position": t(
                "rules.underweight"
                if (m.highlight_equity or 0) < (m.highlight_benchmark or 0)
                else "rules.in_line"
            ),
        },
    ),
    Rule(
        "overlap_high",
        "issue",
        lambda m, th: m.overlap_weight_max is not None and m.overlap_weight_max >= th.overlap_high,
        lambda m, th, t: {
            "pair": m.overlap_weight_max_pair or "?",
            "max": _pct(m.overlap_weight_max),
            "multi": _pct(m.overlap_multi_share),
        },
    ),
    Rule(
        "overlap_tilt",
        "note",
        lambda m, th: (
            m.overlap_max is not None
            and m.overlap_weight_max is not None
            and m.overlap_weight_max < th.overlap_high <= m.overlap_max
        ),
        lambda m, th, t: {
            "pair": m.overlap_max_pair or "?",
            "max": _pct(m.overlap_max),
            "weight": _pct(m.overlap_max_pair_weight),
        },
    ),
    Rule(
        "overlap_low",
        "note",
        lambda m, th: (
            m.overlap_max is not None
            and m.overlap_weight_max is not None
            and max(m.overlap_max, m.overlap_weight_max) < th.overlap_high
        ),
        lambda m, th, t: {"max": _pct(m.overlap_max), "pair": m.overlap_max_pair or "?"},
    ),
    Rule(
        "usd_high",
        "issue",
        lambda m, th: m.usd_share is not None and m.usd_share > th.usd_high,
        lambda m, th, t: {"usd": _pct(m.usd_share)},
    ),
    Rule(
        "us_holdings_high",
        "issue",
        lambda m, th: m.us_holdings_share is not None and m.us_holdings_share > th.us_holdings_high,
        lambda m, th, t: {"us": _pct(m.us_holdings_share)},
    ),
    Rule(
        "usd_contained",
        "note",
        lambda m, th: m.usd_share is not None and m.usd_share <= th.usd_high,
        lambda m, th, t: {"usd": _pct(m.usd_share)},
    ),
    # --- drawdown and stress
    Rule(
        "drawdown_severe",
        "issue",
        lambda m, th: m.max_dd is not None and m.max_dd <= th.maxdd_severe,
        lambda m, th, t: {
            "dd": _pct(m.max_dd),
            "start": m.max_dd_from or "?",
            "end": m.max_dd_to or "?",
            "window": _window(m, t),
        },
    ),
    Rule(
        "drawdown_note",
        "note",
        lambda m, th: m.max_dd is not None and m.max_dd > th.maxdd_severe,
        lambda m, th, t: {
            "dd": _pct(m.max_dd),
            "start": m.max_dd_from or "?",
            "end": m.max_dd_to or "?",
            "window": _window(m, t),
            "worst": _pct(m.worst_pct),
        },
    ),
    Rule(
        "worst_scenario",
        "note",
        lambda m, th: m.worst_pct is not None,
        lambda m, th, t: {
            "name": m.worst_name or "?",
            "kind": t(f"rules.kind.{m.worst_kind}") if m.worst_kind else "?",
            "pct": _pct(m.worst_pct),
            "eur": _eur(abs(m.worst_eur or 0.0)),
        },
    ),
    Rule(
        "mean_historical",
        "note",
        lambda m, th: m.mean_historical_pct is not None,
        lambda m, th, t: {"pct": _pct(m.mean_historical_pct)},
    ),
    Rule(
        "stress_incomplete",
        "issue",
        lambda m, th: bool(m.stress_uncovered),
        lambda m, th, t: {
            "items": "; ".join(
                t("rules.stress_missing", name=name, share=_pct(share))
                for name, share in m.stress_uncovered.items()
            )
        },
    ),
    # --- Monte Carlo
    Rule(
        "mc_projection",
        "note",
        lambda m, th: m.mc_cagr is not None,
        lambda m, th, t: {
            "years": m.mc_horizon_years,
            "cagr": _pct(m.mc_cagr, 1),
            "p5": _eur(m.mc_p5),
            "p95": _eur(m.mc_p95),
        },
    ),
    Rule(
        "below_capital_likely",
        "issue",
        lambda m, th: (
            m.mc_prob_below_capital is not None and m.mc_prob_below_capital > th.below_capital_prob
        ),
        lambda m, th, t: {"years": m.mc_horizon_years, "p": _pct(m.mc_prob_below_capital)},
    ),
    Rule(
        "below_capital_note",
        "note",
        lambda m, th: (
            m.mc_prob_below_capital is not None and m.mc_prob_below_capital <= th.below_capital_prob
        ),
        lambda m, th, t: {"years": m.mc_horizon_years, "p": _pct(m.mc_prob_below_capital)},
    ),
    # --- factors, Black-Litterman, frontier
    Rule(
        "top_factor",
        "note",
        lambda m, th: bool(m.factor_beta),
        lambda m, th, t: {"name": _top_factor(m)[0], "beta": f"{_top_factor(m)[1]:+.2f}"},
    ),
    Rule(
        "bl_views_inert",
        "issue",
        lambda m, th: bool(m.inert_views),
        lambda m, th, t: {"views": ", ".join(m.inert_views)},
    ),
    Rule(
        "sharpe_gap_note",
        "note",
        lambda m, th: _gap(m) is not None,
        lambda m, th, t: {
            "current": f"{m.current_sharpe:.2f}",
            "best": f"{m.max_sharpe:.2f}",
            "gap": f"{_gap(m):+.2f}",
        },
    ),
    Rule(
        "sharpe_gap_large",
        "issue",
        lambda m, th: (gap := _gap(m)) is not None and gap > th.sharpe_gap,
        lambda m, th, t: {"gap": f"{_gap(m):.2f}"},
    ),
)


def evaluate(metrics: Metrics, thresholds: ThresholdsConfig, t: Translator) -> Findings:
    """Run every rule; findings keep the order of :data:`RULES`."""
    buckets: dict[Severity, list[Finding]] = {"strength": [], "issue": [], "note": []}
    for rule in RULES:
        try:
            if not rule.applies(metrics, thresholds):
                continue
            text = t(f"rules.{rule.key}", **rule.params(metrics, thresholds, t))
        except Exception:  # a rule that fails must not block the others
            _log.warning("report rule %s failed", rule.key, exc_info=True)
            continue
        buckets[rule.severity].append(Finding(rule.key, rule.severity, text))
    if metrics.approximate:
        buckets["note"].append(
            Finding("lookthrough_approximate", "note", t("rules.lookthrough_approximate"))
        )
    if not buckets["strength"]:
        buckets["strength"].append(Finding("no_strengths", "strength", t("rules.no_strengths")))
    return Findings(tuple(buckets["strength"]), tuple(buckets["issue"]), tuple(buckets["note"]))
