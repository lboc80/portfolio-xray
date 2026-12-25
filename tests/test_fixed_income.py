"""Regression and unit tests for ``portfolio_xray.fixed_income``.

The regression cases compare against the legacy numbers frozen in
``tests/fixtures/reference.json``: the single portfolio bond (a step-up BTP,
``reference["fixed_income"]["bonds"][0]``) and the four synthetic
``extra_cases`` (zero-coupon, semi-annual fixed-coupon, quarterly
fixed-coupon, already-matured). All five ``BondConfig`` objects are built by
hand here: the portfolio bond from the legacy ``BL_FIXED_INCOME`` entry for
``IT0005547408`` (legacy/portfolio_full_suite_analysis.py lines 127-141,
the authoritative source the reference was generated from), the other four
from each case's ``bond`` sub-dict, which uses the legacy Italian field names.
"""

from __future__ import annotations

from datetime import date

import pytest

from portfolio_xray.config.models import BondConfig, StepUpPeriod
from portfolio_xray.fixed_income import (
    add_months,
    cash_flows,
    modified_duration,
    price_change_for_shock,
    settlement_date,
    yield_to_maturity,
)

AS_OF = date(2025, 6, 30)
# v4.10 prices bonds at the T+2 TARGET settlement date, not at the CSV date.
SETTLED = settlement_date(AS_OF)


def test_as_of_matches_reference_meta(reference: dict[str, object]) -> None:
    assert date.fromisoformat(reference["meta"]["as_of"]) == AS_OF  # type: ignore[index]


def _assert_flows_match(flows: list[tuple[date, float]], expected: list[list[object]]) -> None:
    assert len(flows) == len(expected)
    for (d, amount), (expected_date, expected_amount) in zip(flows, expected, strict=True):
        assert d.isoformat() == expected_date
        assert amount == pytest.approx(expected_amount, rel=1e-9)


def _check_case(bond: BondConfig, market_value: float, case: dict[str, object]) -> None:
    flows, accrued = cash_flows(bond, SETTLED)
    _assert_flows_match(flows, case["cash_flows"])  # type: ignore[arg-type]
    assert accrued == pytest.approx(case["accrued"], rel=1e-9)  # type: ignore[arg-type]
    assert market_value + accrued == pytest.approx(case["dirty_price"], rel=1e-9)  # type: ignore[arg-type]

    ytm = yield_to_maturity(bond, market_value, SETTLED)
    assert ytm == pytest.approx(case["ytm"], abs=1e-6)  # type: ignore[arg-type]

    duration = modified_duration(bond, market_value, SETTLED)
    assert duration == pytest.approx(case["modified_duration"], rel=1e-6)  # type: ignore[arg-type]

    shock = price_change_for_shock(duration, 100)
    assert shock == pytest.approx(case["price_change_100bps"], rel=1e-6)  # type: ignore[arg-type]


# --------------------------------------------------------------------- regression: portfolio bond


def test_portfolio_step_up_bond_matches_reference(reference: dict[str, object]) -> None:
    case = reference["fixed_income"]["bonds"][0]  # type: ignore[index]
    assert case["isin"] == "IT0005547408"
    # Hand-translated from the bond entry of the reference run: nominal=8000.0,
    # accrual start 2023-06-13, maturity 2027-06-13,
    # step_up=[(2023-06-13, 2025-06-13, 0.0325), (2025-06-13, 2027-06-13, 0.0400)],
    # coupon frequency 4, final premium 0.5 %.
    bond = BondConfig(
        isin="IT0005547408",
        name="BTP VALORE GIU27",
        kind="step_up",
        nominal=8000.0,
        accrual_start=date(2023, 6, 13),
        maturity=date(2027, 6, 13),
        coupon_freq=4,
        step_up=[
            StepUpPeriod(start=date(2023, 6, 13), end=date(2025, 6, 13), rate=0.0325),
            StepUpPeriod(start=date(2025, 6, 13), end=date(2027, 6, 13), rate=0.0400),
        ],
        final_premium_pct=0.5,
    )
    market_value = case["value"]  # type: ignore[index]
    _check_case(bond, market_value, case)  # type: ignore[arg-type]


# --------------------------------------------------------------------- regression: extra cases


def test_zero_coupon_extra_case_matches_reference(reference: dict[str, object]) -> None:
    case = reference["fixed_income"]["extra_cases"][0]  # type: ignore[index]
    legacy = case["bond"]  # type: ignore[index]
    assert legacy["tipo"] == "BOT"
    bond = BondConfig(
        isin="XX0000000001",
        name=legacy["nome"],
        kind="zero_coupon",
        nominal=legacy["nominale"],
        maturity=date.fromisoformat(legacy["scadenza"]),
        coupon_pct=0.0,
    )
    _check_case(bond, legacy["valore_attuale"], case)  # type: ignore[arg-type]


def test_semiannual_fixed_coupon_extra_case_matches_reference(
    reference: dict[str, object],
) -> None:
    case = reference["fixed_income"]["extra_cases"][1]  # type: ignore[index]
    legacy = case["bond"]  # type: ignore[index]
    assert legacy["tipo"] == "BTP"
    bond = BondConfig(
        isin="XX0000000002",
        name=legacy["nome"],
        kind="fixed_coupon",
        nominal=legacy["nominale"],
        maturity=date.fromisoformat(legacy["scadenza"]),
        coupon_pct=legacy["cedola_pct"],
    )
    _check_case(bond, legacy["valore_attuale"], case)  # type: ignore[arg-type]


def test_quarterly_fixed_coupon_extra_case_matches_reference(
    reference: dict[str, object],
) -> None:
    case = reference["fixed_income"]["extra_cases"][2]  # type: ignore[index]
    legacy = case["bond"]  # type: ignore[index]
    assert legacy["tipo"] == "BTP"
    bond = BondConfig(
        isin="XX0000000003",
        name=legacy["nome"],
        kind="fixed_coupon",
        nominal=legacy["nominale"],
        maturity=date.fromisoformat(legacy["scadenza"]),
        coupon_pct=legacy["cedola_pct"],
        coupon_freq=legacy["cedola_freq"],
        accrual_start=date.fromisoformat(legacy["godimento"]),
    )
    _check_case(bond, legacy["valore_attuale"], case)  # type: ignore[arg-type]


def test_matured_extra_case_matches_reference(reference: dict[str, object]) -> None:
    case = reference["fixed_income"]["extra_cases"][3]  # type: ignore[index]
    legacy = case["bond"]  # type: ignore[index]
    assert legacy["tipo"] == "BTP"
    bond = BondConfig(
        isin="XX0000000004",
        name=legacy["nome"],
        kind="fixed_coupon",
        nominal=legacy["nominale"],
        maturity=date.fromisoformat(legacy["scadenza"]),
        coupon_pct=legacy["cedola_pct"],
    )

    flows, accrued = cash_flows(bond, AS_OF)
    assert (flows, accrued) == ([], 0.0)
    assert yield_to_maturity(bond, legacy["valore_attuale"], AS_OF) == 0.0
    assert modified_duration(bond, legacy["valore_attuale"], AS_OF) == 0.0

    _check_case(bond, legacy["valore_attuale"], case)  # type: ignore[arg-type]


# --------------------------------------------------------------------- add_months


def test_add_months_crosses_year_boundary() -> None:
    assert add_months(date(2024, 11, 15), 3) == date(2025, 2, 15)
    assert add_months(date(2024, 11, 15), -14) == date(2023, 9, 15)


def test_add_months_clamps_feb29_to_feb28_in_non_leap_target_year() -> None:
    # 2024 is a leap year, 2025 is not: day 29 has no equivalent and clamps to 28.
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)


def test_add_months_keeps_feb29_when_target_year_is_leap() -> None:
    assert add_months(date(2024, 2, 29), 48) == date(2028, 2, 29)


# --------------------------------------------------------------------- cash_flows unit tests


def test_zero_coupon_bond_has_single_flow_and_no_accrued() -> None:
    bond = BondConfig(
        isin="XX0000000005",
        name="Zero coupon unit test",
        kind="zero_coupon",
        nominal=1000.0,
        maturity=date(2030, 1, 1),
    )
    flows, accrued = cash_flows(bond, AS_OF)
    assert flows == [(date(2030, 1, 1), 1000.0)]
    assert accrued == 0.0


def test_long_ago_issue_without_accrual_start_terminates_with_sane_schedule() -> None:
    """A fixed-coupon bond with no ``accrual_start`` and a monthly coupon
    (``coupon_freq=12``) maturing 50 years out.

    The backward-generating loop in ``cash_flows`` always terminates because
    ``step = 12 // freq >= 1`` (guaranteed by ``BondConfig.coupon_freq``'s
    ``le=12`` bound -- if ``step`` could be 0, ``d`` would stay pinned at
    maturity, which is always after ``as_of`` on this branch, and the loop
    would never end) and the generated date ``d`` decreases monotonically by
    ``step`` months each iteration while the stop condition is
    ``d < add_months(as_of, -step)``: since ``d`` starts above that threshold
    (it is near maturity, decades in the future) and strictly decreases every
    step, it must cross the threshold after a bounded number of iterations --
    roughly ``(maturity - as_of) / step`` -- long before it could ever reach
    the ``accrual_start`` fallback of year 1900. No accrual_start is needed to
    bound the loop.
    """
    bond = BondConfig(
        isin="XX0000000006",
        name="Long-ago issue, monthly coupon",
        kind="fixed_coupon",
        nominal=1000.0,
        maturity=date(AS_OF.year + 50, AS_OF.month, 1),
        coupon_pct=1.2,
        coupon_freq=12,
    )
    flows, accrued = cash_flows(bond, AS_OF)
    # Exactly 50 years of monthly coupons: 2025-07-01 .. 2075-06-01.
    assert len(flows) == 600
    assert flows[0] == (date(2025, 7, 1), pytest.approx(1.0))
    assert flows[-1][0] == date(2075, 6, 1)
    assert flows[-1][1] == pytest.approx(1001.0)
    assert all(d > AS_OF for d, _ in flows)
    assert accrued == pytest.approx(1000.0 * 0.012 / 12 * 29 / 30)


def test_settlement_date_skips_weekends_and_target_holidays() -> None:
    assert settlement_date(date(2025, 6, 30)) == date(2025, 7, 2)
    assert settlement_date(date(2025, 6, 27)) == date(2025, 7, 1)  # Fri -> Tue
    # Good Friday 2025-04-18 and Easter Monday 2025-04-21 are closed.
    assert settlement_date(date(2025, 4, 17)) == date(2025, 4, 23)
    # 24 Dec 2025 (Wed): 25 and 26 are closed -> Tue 30.
    assert settlement_date(date(2025, 12, 24)) == date(2025, 12, 30)


@pytest.mark.parametrize(
    ("price", "days"),
    [
        (50.0, 91),  # about +1500 %/year: far above the usual bracket
        (90.0, 365),  # inside it
        (100.0, 365),  # zero
        (100.0, 91),
        (110.0, 365),  # negative
        (300.0, 91),  # below -50 %
    ],
)
def test_ytm_is_found_outside_the_usual_bracket(price: float, days: int) -> None:
    from portfolio_xray.fixed_income.ytm import solve_ytm

    as_of = date(2026, 1, 1)
    maturity = date.fromordinal(as_of.toordinal() + days)
    expected = (100.0 / price) ** (365.25 / days) - 1  # the exact zero-coupon yield
    assert solve_ytm(price, [(maturity, 100.0)], as_of) == pytest.approx(expected, rel=1e-9)


def test_ytm_without_a_root_is_an_error() -> None:
    from portfolio_xray.fixed_income.ytm import solve_ytm

    with pytest.raises(ValueError, match="no yield"):
        solve_ytm(0.0, [(date(2027, 1, 1), 100.0)], date(2026, 1, 1))
