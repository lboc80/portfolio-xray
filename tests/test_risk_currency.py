"""Regression of the currency exposure aggregation against the legacy.

The numbers come from ``tests/fixtures/reference.json``, produced by the
legacy script on the reference scenario with the clock frozen at 2025-06-30.
"""

from __future__ import annotations

from typing import Any

import pytest

from portfolio_analyzer.risk.currency import exposure, exposure_metrics

#: The legacy currency-map key "ALTRO" ("other") is renamed to "OTHER" here,
#: on both sides of the comparison, per the mission's explicit instruction
#: (no general-purpose renaming utility is introduced for a single label).
_ALTRO_TO_OTHER = {"ALTRO": "OTHER"}


def _rename_altro(mapping: dict[str, float]) -> dict[str, float]:
    return {_ALTRO_TO_OTHER.get(k, k): v for k, v in mapping.items()}


@pytest.fixture
def equity_values(reference: dict[str, Any], by_ticker: Any) -> dict[str, float]:
    return by_ticker(reference["portfolio"]["etf_values"])


@pytest.fixture
def bond_values(reference: dict[str, Any]) -> dict[str, float]:
    # Already ISIN-keyed in the fixture: bonds have no ticker.
    return reference["portfolio"]["bond_values"]


@pytest.fixture
def currency_map(reference: dict[str, Any]) -> dict[str, dict[str, float]]:
    raw = reference["legacy_config"]["CURRENCY_MAP"]
    return {ticker: _rename_altro(shares) for ticker, shares in raw.items()}


def test_exposure_matches_the_legacy_aggregation(
    reference: dict[str, Any],
    equity_values: dict[str, float],
    bond_values: dict[str, float],
    currency_map: dict[str, dict[str, float]],
) -> None:
    exposure_by_currency, missing = exposure(equity_values, bond_values, currency_map)

    expected = _rename_altro(reference["currency"]["exposure"])
    assert exposure_by_currency.keys() == expected.keys()
    for currency, value in expected.items():
        assert exposure_by_currency[currency] == pytest.approx(value, rel=1e-6)
    assert missing == []


def test_exposure_metrics_match_the_legacy_metriche(
    reference: dict[str, Any],
    equity_values: dict[str, float],
    bond_values: dict[str, float],
    currency_map: dict[str, dict[str, float]],
) -> None:
    exposure_by_currency, _ = exposure(equity_values, bond_values, currency_map)
    total_value = reference["portfolio"]["total_value"]

    metrics = exposure_metrics(exposure_by_currency, total_value)
    expected = reference["currency"]["metrics"]

    assert metrics["usd_pct"] == pytest.approx(expected["usd_pct"], rel=1e-6)
    assert metrics["eur_pct"] == pytest.approx(expected["eur_pct"], rel=1e-6)
    if "jpy_pct" in expected:
        assert metrics["jpy_pct"] == pytest.approx(expected["jpy_pct"], rel=1e-6)


def test_missing_currency_map_entry_is_reported() -> None:
    exposure_by_currency, missing = exposure(
        {"KNOWN": 100.0, "UNKNOWN": 50.0},
        {},
        {"KNOWN": {"EUR": 1.0}},
    )
    assert exposure_by_currency == {"EUR": 100.0}
    assert missing == ["UNKNOWN"]


def test_small_exposures_are_dropped() -> None:
    exposure_by_currency, _ = exposure(
        {"A": 1.0},
        {},
        {"A": {"EUR": 0.3, "JPY": 0.7}},
    )
    # EUR contribution is 0.3 (<= 0.5 default threshold) -> dropped.
    assert exposure_by_currency == {"JPY": pytest.approx(0.7)}
