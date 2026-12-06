"""Hand-made cases for the two price repairs.

The regression against the legacy numbers lives in ``test_prices_splice.py``;
here every input is built by hand so that each branch of the legacy logic is
pinned on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.cleaning import (
    fix_level_shifts_against_proxy,
    remove_transient_spikes,
)


def daily(values: list[float], start: str = "2024-01-01") -> pd.Series:
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, name="TEST")


# --------------------------------------------------------------- spikes
def test_spike_that_reverts_is_replaced_by_the_last_good_price() -> None:
    prices = daily([100.0, 100.0, 115.0, 115.0, 100.5, 101.0, 101.0])
    d = Diagnostics()
    out = remove_transient_spikes(prices, "TEST", diagnostics=d)
    assert list(out) == [100.0, 100.0, 100.0, 100.0, 100.5, 101.0, 101.0]
    assert out.index.equals(prices.index) and out.name == "TEST"
    assert d.codes() == ["spikes_removed"]
    assert d[0].context["count"] == 2 and d[0].severity == "info"
    assert list(prices) == [100.0, 100.0, 115.0, 115.0, 100.5, 101.0, 101.0]  # input untouched


def test_permanent_move_is_left_alone() -> None:
    prices = daily([100.0, 100.0, 115.0, 116.0, 117.0, 118.0, 119.0])
    d = Diagnostics()
    out = remove_transient_spikes(prices, "TEST", diagnostics=d)
    assert out is prices and d.codes() == []


def test_reversion_after_the_window_is_left_alone() -> None:
    # back to the base only on the seventh observation: beyond max_days=5
    prices = daily([100.0] + [115.0] * 6 + [100.0, 100.0])
    assert remove_transient_spikes(prices, "TEST") is prices


def test_series_shorter_than_three_points() -> None:
    short = daily([100.0, 130.0])
    assert remove_transient_spikes(short, "TEST") is short


def test_adaptive_threshold_protects_a_volatile_series() -> None:
    """A 9 % jump is bad data for a calm series, noise for a wild one."""
    rng = np.random.default_rng(0)
    calm = daily(list(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 60)))))
    wild = daily(list(100 * np.exp(np.cumsum(rng.normal(0, 0.05, 60)))))
    for base, expected in ((calm, True), (wild, False)):
        prices = base.copy()
        prices.iloc[30] = prices.iloc[29] * 1.09
        prices.iloc[31] = prices.iloc[29]
        d = Diagnostics()
        out = remove_transient_spikes(prices, "TEST", diagnostics=d)
        assert bool(out.iloc[30] != prices.iloc[30]) is expected
        assert d.has("spikes_removed") is expected


# --------------------------------------------------------------- level shifts
def returns(values: list[float], start: str = "2024-01-01") -> pd.Series:
    return daily(values, start)


def test_persistent_daily_shift_is_repaired() -> None:
    direct = returns([0.0] * 10)
    direct.iloc[3] = -0.15  # a currency-scale error: never reabsorbed
    proxy = returns([0.001] * 10)
    d = Diagnostics()
    out = fix_level_shifts_against_proxy(direct, proxy, "TEST", "1d", d)
    assert out.iloc[3] == pytest.approx(0.001)
    assert list(out.drop(out.index[3])) == list(direct.drop(direct.index[3]))
    assert out.index.equals(direct.index)
    assert d.codes() == ["level_shifts_repaired"] and d[0].context["count"] == 1


def test_one_day_differential_that_cancels_is_not_repaired() -> None:
    """European closes lag Wall Street: a big one-day gap that reverses the
    next day is a timing artefact, not bad data."""
    direct = returns([0.0] * 10)
    direct.iloc[4] = -0.12
    direct.iloc[5] = +0.12
    proxy = returns([0.0] * 10)
    d = Diagnostics()
    out = fix_level_shifts_against_proxy(direct, proxy, "TEST", "1d", d)
    assert out is direct and d.codes() == []


def test_monthly_branch_only_checks_young_listings() -> None:
    long_direct = pd.Series(
        [0.0] * 24, index=pd.date_range("2023-01-31", periods=24, freq="ME"), name="TEST"
    )
    long_direct.iloc[3] = -0.20
    long_proxy = pd.Series(0.0, index=long_direct.index)
    assert fix_level_shifts_against_proxy(long_direct, long_proxy, "T", "1mo") is long_direct

    young_direct = long_direct.iloc[:10].copy()
    young_proxy = long_proxy.iloc[:10]
    d = Diagnostics()
    out = fix_level_shifts_against_proxy(young_direct, young_proxy, "T", "1mo", d)
    assert out.iloc[3] == pytest.approx(0.0) and d.has("level_shifts_repaired")


def test_empty_inputs_are_returned_unchanged() -> None:
    empty = pd.Series(dtype=float)
    some = returns([0.0, 0.01])
    assert fix_level_shifts_against_proxy(empty, some, "T", "1d") is empty
    assert fix_level_shifts_against_proxy(some, empty, "T", "1d") is some


def test_non_overlapping_proxy_leaves_the_returns_unchanged() -> None:
    direct = returns([0.0, -0.2, 0.0], start="2024-06-03")
    proxy = returns([0.0, 0.0, 0.0], start="2020-01-01")
    assert fix_level_shifts_against_proxy(direct, proxy, "T", "1d") is direct
