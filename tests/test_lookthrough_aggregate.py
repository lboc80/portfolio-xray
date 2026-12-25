"""Look-through aggregation: the reference run's rows, coverage, company /
country / sector tables and concentration metrics, rebuilt from the issuer
fakes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_xray.config import AppConfig
from portfolio_xray.config.models import HighlightGroup
from portfolio_xray.lookthrough.aggregate import (
    FundInput,
    build_lookthrough,
    by_company,
    by_country,
    by_sector,
    concentration_metrics,
    coverage_summary,
    match_group,
    to_export_frame,
)
from portfolio_xray.lookthrough.fetch import FundHoldings
from portfolio_xray.testing.scenario import ReferenceScenario, reference_scenario
from tests.test_lookthrough_fetch import EQUITY_ETFS, lookup
from tests.test_lookthrough_normalize import COUNTRY_IT_TO_EN, SECTOR_IT_TO_EN, fixed_key

IT_TO_EN_COUNTRY = {**COUNTRY_IT_TO_EN, "Altri paesi": "Other countries", "n.d.": "n/a"}
IT_TO_EN_SECTOR = {**SECTOR_IT_TO_EN, "n.d.": "n/a"}


def frame_of(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(payload["data"], columns=payload["columns"])


def english(name: str) -> str:
    name = name.replace("(ETF interno:", "(internal ETF:")
    name = name.replace("(altri titoli non dettagliati - ", "(other holdings not itemised - ")
    for it, en in IT_TO_EN_COUNTRY.items():
        name = name.replace(f"- {it})", f"- {en})")
    return name


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


@pytest.fixture(scope="module")
def built(
    scenario: ReferenceScenario,
    example_config: AppConfig,
    reference: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = reference["portfolio"]["etf_values"]
    directory = tmp_path_factory.mktemp("holdings")
    funds = [
        FundInput(t, values[t], lookup(example_config, t, scenario.http, directory))
        for t in EQUITY_ETFS
    ]
    return build_lookthrough(funds)


@pytest.fixture(scope="module")
def rows(built: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    return built[0]


@pytest.fixture(scope="module")
def companies(rows: pd.DataFrame) -> pd.DataFrame:
    return by_company(rows)


def test_rows_match_the_reference(rows: pd.DataFrame, reference: dict[str, Any]) -> None:
    ref = frame_of(reference["lookthrough"]["rows"])
    assert rows["fund"].tolist() == ref["ETF"].tolist()  # funds by decreasing value
    assert rows["name"].tolist() == [english(n) for n in ref["nome"]]
    assert rows["isin"].tolist() == ref["isin"].tolist()
    assert rows["country"].tolist() == [IT_TO_EN_COUNTRY.get(c, c) for c in ref["paese"]]
    assert rows["sector"].tolist() == [IT_TO_EN_SECTOR.get(s, s) for s in ref["settore"]]
    assert rows["weight"].to_numpy() == pytest.approx(ref["peso"].to_numpy(), rel=1e-9)
    assert rows["residual"].tolist() == ref["residuo"].tolist()
    assert rows["value_eur"].to_numpy() == pytest.approx(ref["valore_eur"].to_numpy(), rel=1e-9)
    # the key of a residual row repeats its name, so only itemised keys are language-free
    itemised = ~rows["residual"]
    legacy = ref.loc[itemised.to_numpy(), "chiave"]
    assert rows.loc[itemised, "key"].tolist() == [fixed_key(k) for k in legacy]


def test_coverage_matches_the_reference(
    built: tuple[pd.DataFrame, pd.DataFrame], reference: dict[str, Any]
) -> None:
    coverage = built[1]
    ref = frame_of(reference["lookthrough"]["coverage"])
    assert coverage["fund"].tolist() == ref["ETF"].tolist()
    assert coverage["value"].to_numpy() == pytest.approx(ref["valore"].to_numpy())
    assert coverage["count"].tolist() == ref["n"].tolist()
    assert coverage["covered"].to_numpy() == pytest.approx(ref["coperto"].to_numpy())
    summary = coverage_summary(coverage)
    metrics = reference["section_metrics"]["Concentrazione"]
    assert summary.covered_value / summary.equity_value == pytest.approx(
        metrics["lookthrough_copertura"]
    )
    assert summary.approximate == metrics["lookthrough_approssimato"]
    assert summary.proxy_funds == ("IS3N",)
    assert summary.fraction == pytest.approx(metrics["lookthrough_copertura"])


def test_by_company_matches_the_reference(
    companies: pd.DataFrame, reference: dict[str, Any]
) -> None:
    ref = frame_of(reference["lookthrough"]["by_company"])
    assert len(companies) == len(ref)
    # Companies with the same value tie: their relative order is not part of
    # the contract (the reference was dumped with an unstable sort), so both
    # sides are put in a canonical order before comparing.
    ours = pd.DataFrame(
        {
            "company": companies["company"],
            "country": companies["country"],
            "sector": companies["sector"],
            "value": companies["value"].round(6),
            "funds": companies["funds"],
        }
    )
    theirs = pd.DataFrame(
        {
            "company": ref["Azienda"],
            "country": [IT_TO_EN_COUNTRY.get(c, c) for c in ref["Paese"]],
            "sector": [IT_TO_EN_SECTOR.get(s, s) for s in ref["Settore"]],
            "value": ref["Valore"].round(6),
            "funds": ref["ETF"],
        }
    )
    order = ["value", "company"]
    ours = ours.sort_values(order, ascending=[False, True]).reset_index(drop=True)
    theirs = theirs.sort_values(order, ascending=[False, True]).reset_index(drop=True)
    assert ours["company"].tolist() == theirs["company"].tolist()
    assert ours["country"].tolist() == theirs["country"].tolist()
    assert ours["sector"].tolist() == theirs["sector"].tolist()
    assert ours["funds"].tolist() == theirs["funds"].tolist()
    assert ours["value"].to_numpy() == pytest.approx(theirs["value"].to_numpy(), rel=1e-9)
    assert companies["value"].is_monotonic_decreasing


def test_by_country_and_sector_match_the_reference(
    rows: pd.DataFrame, reference: dict[str, Any]
) -> None:
    lt = reference["lookthrough"]
    country = by_country(rows)
    ref_country = lt["by_country"]
    assert country.index.tolist() == [IT_TO_EN_COUNTRY.get(c, c) for c in ref_country["index"]]
    assert country.to_numpy() == pytest.approx(ref_country["values"], rel=1e-9)
    sector = by_sector(rows)
    ref_sector = lt["by_sector"]
    assert sector.index.tolist() == [IT_TO_EN_SECTOR.get(s, s) for s in ref_sector["index"]]
    assert sector.to_numpy() == pytest.approx(ref_sector["values"], rel=1e-9)
    assert float(rows["value_eur"].sum()) == pytest.approx(lt["equity_base"])


def test_concentration_matches_the_reference(
    rows: pd.DataFrame, companies: pd.DataFrame, reference: dict[str, Any]
) -> None:
    metrics = reference["section_metrics"]["Concentrazione"]
    c = concentration_metrics(
        reference["portfolio"]["etf_values"],
        rows,
        companies,
        reference["portfolio"]["total_value"],
        highlight_patterns=HighlightGroup().patterns,
        benchmark="EUNL.DE",
    )
    assert c.hhi_funds == pytest.approx(metrics["hhi_etf"])
    assert c.effective_funds == pytest.approx(1.0 / metrics["hhi_etf"])
    assert c.hhi_companies == pytest.approx(metrics["hhi_titoli"])
    assert c.effective_companies == pytest.approx(metrics["enb_titoli"])
    assert c.top_shares[10] == pytest.approx(metrics["peso_top10"])
    assert c.highlight_portfolio == pytest.approx(metrics["peso_mag7"])
    assert c.highlight_benchmark == pytest.approx(metrics["mag7_bench"])
    assert c.highlight_benchmark == pytest.approx(
        reference["lookthrough"]["highlight_group_bench_share"]
    )
    assert c.country_shares["United States"] == pytest.approx(metrics["usa_titoli_pct"])
    assert c.n_companies == len(companies)
    assert c.top_shares[10] <= c.top_shares[50] <= c.top_shares[100]


def test_highlight_group_is_anchored(reference: dict[str, Any]) -> None:
    patterns = HighlightGroup().patterns
    for name, expected in reference["lookthrough"]["highlight_examples"].items():
        assert match_group(name, patterns) is expected, name


# --------------------------------------------------------------- edge cases
def test_a_fund_without_data_is_one_explicit_residual_row() -> None:
    missing = FundHoldings(
        None, "N/D: exact issuer file required in holdings/", None, "N/D", "missing"
    )
    rows, coverage = build_lookthrough([FundInput("VWCE.DE", 1000.0, missing)])
    assert rows["name"].tolist() == ["(data not available - VWCE)"]
    assert rows["residual"].tolist() == [True]
    assert rows["value_eur"].tolist() == [1000.0]
    assert coverage.loc[0, "count"] == 0 and coverage.loc[0, "covered"] == 0.0
    assert by_company(rows).empty
    assert coverage_summary(coverage).fraction == 0.0
    c = concentration_metrics(
        {"VWCE.DE": 1000.0}, rows, by_company(rows), 1000.0, highlight_patterns=["X"]
    )
    assert np.isnan(c.hhi_companies) and c.n_companies == 0 and c.highlight_benchmark is None


def test_no_funds_gives_empty_tables() -> None:
    rows, coverage = build_lookthrough([])
    assert rows.empty and coverage.empty


def test_export_frame_lists_companies_then_residuals(
    rows: pd.DataFrame, companies: pd.DataFrame, reference: dict[str, Any]
) -> None:
    total = reference["portfolio"]["total_value"]
    out = to_export_frame(companies, rows, total)
    n_residual = int(rows["residual"].sum())
    assert len(out) == len(companies) + n_residual
    first = out.iloc[0]
    assert first["Company"] == companies.loc[0, "company"]
    assert first["Weight_pct_portfolio"] == pytest.approx(
        companies.loc[0, "value"] / total * 100, abs=1e-4
    )
    assert out["Company"].iloc[-1].endswith("]")
