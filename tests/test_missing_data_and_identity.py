"""Missing data is not a zero, a company is counted once, and only equity funds
are looked through."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from portfolio_xray.config import AppConfig
from portfolio_xray.config.models import HistoricalScenario, InstrumentConfig
from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.lookthrough.aggregate import FundInput, build_lookthrough, by_company
from portfolio_xray.lookthrough.fetch import FundHoldings
from portfolio_xray.lookthrough.normalize import company_key
from portfolio_xray.pipeline import run_lookthrough
from portfolio_xray.portfolio.infer import asset_class_of
from portfolio_xray.risk.stress import StressResult, by_loss, run_historical

CRISIS = HistoricalScenario(name="crisis", start=date(2007, 10, 9), end=date(2009, 3, 9))


def replayed(
    values: dict[str, float],
    changes: dict[str, float | None],
    min_coverage: float = 0.9,
    bonds: dict[str, float] | None = None,
) -> StressResult:
    replay = {"crisis": {t: (c, "n/a" if c is None else "direct") for t, c in changes.items()}}
    bonds = bonds or {}
    total = sum(values.values()) + sum(bonds.values())
    durations, names = dict.fromkeys(bonds, 5.0), {b: b for b in bonds}
    (result,) = run_historical(
        [CRISIS], replay, values, bonds, durations, names, total, min_coverage
    )
    return result


# ------------------------------------------------------------------- stress
def test_a_scenario_with_too_little_data_has_no_loss() -> None:
    result = replayed({"A": 81.0, "B": 19.0}, {"A": None, "B": -0.5})
    assert (result.loss_amount, result.loss_pct, result.value_after) == (None, None, None)
    assert result.detail["A"] == (None, "n/a") and result.detail["B"] == (-0.5, "direct")


def test_a_small_gap_leaves_the_loss_of_the_covered_part() -> None:
    result = replayed({"A": 10.0, "B": 90.0}, {"A": None, "B": -0.5})
    assert result.loss_pct == pytest.approx(-0.45)


def test_no_data_at_all_is_never_a_zero_loss() -> None:
    assert replayed({"A": 100.0}, {"A": None}, min_coverage=0.0).loss_pct is None


def test_bonds_count_as_covered() -> None:
    result = replayed({"A": 5.0}, {"A": None}, bonds={"BTP": 95.0})
    assert result.loss_pct == pytest.approx(0.0)


def test_scenarios_without_a_loss_sort_last() -> None:
    unknown = replayed({"A": 1.0}, {"A": None})
    mild, bad = replayed({"A": 1.0}, {"A": -0.1}), replayed({"A": 1.0}, {"A": -0.4})
    assert by_loss([unknown, mild, bad]) == [bad, mild, unknown]


# ---------------------------------------------------------------- companies
@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Eli Lilly & Co", "ELI LILLY"),
        ("JPMorgan Chase & Co.", "JPMorgan Chase"),
        ("Merck & Co Inc", "MERCK & CO. INC."),
    ],
)
def test_and_co_is_dropped_whole(one: str, other: str) -> None:
    assert company_key(one) == company_key(other)


def test_the_two_mercks_stay_apart() -> None:
    assert company_key("Merck & Co Inc") != company_key("Merck KGaA")


def fund(ticker: str, value: float, *rows: tuple[str, str, float]) -> FundInput:
    frame = pd.DataFrame(rows, columns=["name", "isin", "weight"])
    frame = frame.assign(country="United States", sector="Health Care", residual=False)
    return FundInput(ticker, value, FundHoldings(frame, "test", None, "", "download"))


def test_the_isin_joins_names_and_names_join_share_classes() -> None:
    rows, _ = build_lookthrough(
        [
            fund("A", 100.0, ("GSK", "GB00BN7SWP63", 50.0), ("Alphabet A", "US02079K3059", 50.0)),
            fund(
                "B",
                100.0,
                ("GlaxoSmithKline", "GB00BN7SWP63", 50.0),
                ("Alphabet Inc Class C", "US02079K1079", 50.0),
            ),
        ]
    )
    companies = by_company(rows)
    assert len(companies) == 2
    assert companies["funds"].tolist() == ["A, B", "A, B"]


@pytest.mark.parametrize("isin", ["", "Unassigned", "-"])
def test_a_missing_isin_joins_nothing(isin: str) -> None:
    rows, _ = build_lookthrough([fund("A", 100.0, ("One", isin, 50.0), ("Two", isin, 50.0))])
    assert len(by_company(rows)) == 2


# -------------------------------------------------------------- asset class
@pytest.mark.parametrize(
    ("focus", "expected"),
    [
        ("Equity, World", "equity"),
        ("Bonds, EUR, World, Corporate, All maturities", "bond"),
        ("Commodities, Broad market", "commodity"),
        ("", None),
        ("Something new", None),
    ],
)
def test_asset_class_from_the_focus(focus: str, expected: str | None) -> None:
    assert asset_class_of(focus) == expected


def test_only_equity_funds_are_looked_through() -> None:
    isins = {"EQ": "IE00B4L5Y983", "BOND": "IE00B3F81R35"}
    config = AppConfig(
        instruments={
            isins["EQ"]: InstrumentConfig(ticker="EQ"),
            isins["BOND"]: InstrumentConfig(ticker="BOND", asset_class="bond"),
        }
    )
    asked: list[str] = []

    def get(url: str, *args: object, **kwargs: object) -> object:
        asked.append(url)
        raise OSError("offline")

    diagnostics = Diagnostics()
    values = {"EQ": 60.0, "BOND": 40.0}
    run_lookthrough(config, values, 100.0, isins, get=get, diagnostics=diagnostics)  # type: ignore[arg-type]
    assert asked and not any(isins["BOND"] in url for url in asked)
    (note,) = [d for d in diagnostics if d.code == "lookthrough_not_equity"]
    assert note.context["tickers"] == "BOND"

    equity = fund("EQ", 60.0, ("Apple", "US0378331005", 100.0))
    section = run_lookthrough(config, values, 100.0, isins, fetched=[equity])
    assert section is not None
    assert section.concentration.highlight_portfolio == pytest.approx(0.6)
    assert section.concentration.highlight_equity == pytest.approx(1.0)
    assert section.coverage_summary.fraction == pytest.approx(1.0)
