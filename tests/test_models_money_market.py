"""Measured money-market yield (legacy v4.10 ``rendimento_monetario``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.models.money_market import money_market_yield


def _series(daily_rate: float, days: int = 200, end: str = "2025-06-30") -> pd.Series:
    idx = pd.bdate_range(end=end, periods=days)
    return pd.Series(100 * (1 + daily_rate) ** np.arange(days), index=idx)


def test_yield_is_measured_over_the_window_and_annualised_on_the_actual_span() -> None:
    s = _series(0.00008)
    result = money_market_yield(s, 91, fallback=0.035)
    end = s.index[-1]
    base = s[s.index <= end - pd.Timedelta(days=91)]
    span = (end - base.index[-1]).days
    expected = (s.iloc[-1] / base.iloc[-1]) ** (365.0 / span) - 1
    assert result.measured and result.value == pytest.approx(expected)
    assert span >= 91 and "measured" in result.source


@pytest.mark.parametrize(
    ("prices", "reason"),
    [
        (None, "no price series"),
        (_series(0.00008, days=15), "only 15 prices"),
        (_series(0.00008, days=40), "shorter than 91 days"),
        (_series(0.01), "implausible"),  # ~ +3700 %/year
        (_series(-0.01), "implausible"),
    ],
)
def test_falls_back_to_the_risk_free_rate(prices: pd.Series | None, reason: str) -> None:
    result = money_market_yield(prices, 91, fallback=0.035)
    assert not result.measured and result.value == 0.035
    assert reason in result.source and "risk-free" in result.source


def test_matches_the_legacy_on_the_reference_scenario(reference: dict[str, Any]) -> None:
    from portfolio_analyzer.testing.scenario import reference_scenario
    from tests.test_prices_splice import make_fetch

    scenario = reference_scenario()
    assert set(reference["money_market_yields"]) == {"XEON.DE"}
    series = make_fetch(scenario)("XEON.DE", "1y", "1d")
    result = money_market_yield(series, 91, fallback=0.035)
    assert result.measured
    assert result.value == pytest.approx(reference["money_market_yields"]["XEON.DE"], abs=1e-9)
