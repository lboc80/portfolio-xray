"""The rules engine: the reference run fires the same rules as the legacy
suite did, and the edge cases degrade quietly."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from portfolio_xray.config import AppConfig
from portfolio_xray.config.models import ThresholdsConfig
from portfolio_xray.report import rules as rules_module
from portfolio_xray.report.i18n import Translator
from portfolio_xray.report.metrics import Metrics, from_analysis
from portfolio_xray.report.rules import RULES, Rule, evaluate
from tests.test_pipeline import analysis, scenario  # noqa: F401  (module fixtures)

TH = ThresholdsConfig()
EN = Translator("en")


def test_the_reference_run_fires_the_legacy_rules(
    analysis: Any,  # noqa: F811
    example_config: AppConfig,
) -> None:
    metrics = from_analysis(analysis, example_config)
    found = evaluate(metrics, example_config.model.thresholds, EN)
    assert [f.key for f in found.strengths] == ["bonds_contain_vol"]
    assert [f.key for f in found.issues] == [
        "enb_low",
        "risk_amplifiers",
        "overlap_high",
        "usd_high",
        "us_holdings_high",
        "bl_views_inert",
    ]
    assert [f.key for f in found.notes] == [
        "highlight_in_line",
        "drawdown_note",
        "worst_scenario",
        "mean_historical",
        "mc_projection",
        "below_capital_note",
        "top_factor",
        "sharpe_gap_note",
        "lookthrough_approximate",
    ]
    texts = {f.key: f.text for f in (*found.strengths, *found.issues, *found.notes)}
    assert "Low effective number of bets: 3.4 out of 8 assets" in texts["enb_low"]
    assert "pair EUNL/SXR8" in texts["overlap_high"]
    assert "underweight against the market" in texts["highlight_in_line"]
    assert "does not include the 2008 crisis" in texts["drawdown_note"]
    assert "(Global financial crisis 2008, historical)" in texts["worst_scenario"]
    italian = evaluate(metrics, example_config.model.thresholds, Translator("it"))
    assert italian.rule_keys() == found.rule_keys()
    assert "Concentrazione valutaria USD" in italian.issues[3].text


def test_no_metrics_means_no_findings_but_the_fallback_strength() -> None:
    found = evaluate(Metrics(), TH, EN)
    assert [f.key for f in found.strengths] == ["no_strengths"]
    assert not found.issues and not found.notes


def test_thresholds_decide_which_side_of_a_rule_fires() -> None:
    low = Metrics(usd_share=0.40, max_dd=-0.30, mc_prob_below_capital=0.1)
    high = replace(low, usd_share=0.60, max_dd=-0.45, mc_prob_below_capital=0.3)
    assert {"usd_contained", "drawdown_note", "below_capital_note"} <= set(
        evaluate(low, TH, EN).rule_keys()
    )
    keys = evaluate(high, TH, EN).rule_keys()
    assert {"usd_high", "drawdown_severe", "below_capital_likely"} <= set(keys)
    assert "usd_contained" not in keys


def test_a_window_without_2008_says_so() -> None:
    m = Metrics(max_dd=-0.1, max_dd_from="2015-01-02", max_dd_to="2025-01-02")
    text = next(f.text for f in evaluate(m, TH, EN).notes if f.key == "drawdown_note")
    assert "does not include the 2008 crisis" in text
    m = Metrics(max_dd=-0.1, max_dd_from="2005-01-03", max_dd_to="2025-01-02")
    text = next(f.text for f in evaluate(m, TH, EN).notes if f.key == "drawdown_note")
    assert "includes the 2008 crisis" in text


def test_a_rule_that_fails_does_not_block_the_others() -> None:
    # enb set but n_assets missing: that rule is skipped, the rest still run
    m = Metrics(enb=2.0, n_assets=None, usd_share=0.9)
    assert "usd_high" in evaluate(m, TH, EN).rule_keys()


def test_a_rule_that_fails_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(m: Metrics, th: ThresholdsConfig) -> bool:
        raise ZeroDivisionError

    failing = Rule("broken", "issue", broken, lambda m, th, t: {})
    monkeypatch.setattr(rules_module, "RULES", (failing, *RULES))
    with caplog.at_level("WARNING", logger="portfolio_xray.report.rules"):
        findings = evaluate(Metrics(usd_share=0.9), TH, EN)
    assert "usd_high" in findings.rule_keys()
    assert any("failed" in r.getMessage() and r.exc_info for r in caplog.records)


def test_every_rule_has_a_message_in_both_languages() -> None:
    for language in ("en", "it"):
        t = Translator(language)
        for rule in RULES:
            assert t(f"rules.{rule.key}")  # raises if the key is missing


@pytest.mark.parametrize("key", [r.key for r in RULES])
def test_rule_keys_are_unique(key: str) -> None:
    assert [r.key for r in RULES].count(key) == 1


@pytest.mark.parametrize(
    ("contained", "weights", "expected"),
    [
        (0.97, 0.90, "overlap_high"),  # two world funds
        (0.97, 0.27, "overlap_tilt"),  # a small factor fund next to a world fund
        (0.30, 0.60, "overlap_high"),
        (0.05, 0.02, "overlap_low"),
    ],
)
def test_only_equal_weights_make_two_funds_duplicates(
    contained: float, weights: float, expected: str
) -> None:
    m = Metrics(
        overlap_max=contained,
        overlap_max_pair="A/B",
        overlap_max_pair_weight=weights,
        overlap_weight_max=weights,
        overlap_weight_max_pair="A/B",
    )
    fired = [k for k in evaluate(m, TH, EN).rule_keys() if k.startswith("overlap_")]
    assert fired == [expected]
