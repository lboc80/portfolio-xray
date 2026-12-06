"""Sanity checks on ``tests/fixtures/reference.json``.

They do not re-run the legacy; they catch a broken or inconsistent dump early
(weights that do not sum to one, percentiles out of order, metrics returned by
the ``run_*`` sections that disagree with the intermediate objects).
"""

from __future__ import annotations

from typing import Any

import pytest

APPROX = pytest.approx


def frame(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows of a serialised DataFrame as dicts."""
    return [dict(zip(d["columns"], row, strict=True)) for row in d["data"]]


def test_fixture_matches_its_inputs(reference: dict[str, Any]) -> None:
    """The fixture is stale if any input it was generated from changed."""
    from tests.tools.make_reference import input_digests

    current = input_digests()
    recorded = {k: v for k, v in reference["meta"]["input_sha256"].items() if k in current}
    assert recorded == current, (
        "reference.json was generated from different inputs: regenerate it with "
        "`python -m tests.tools.make_reference` only if the change is intended, "
        "and explain the change in the commit message"
    )


def test_legacy_config_is_captured(reference: dict[str, Any]) -> None:
    cfg = reference["legacy_config"]
    assert set(cfg["ISIN_TO_YF"].values()) == set(reference["portfolio"]["etf_positions"])
    assert len(cfg["ISIN_TO_YF"]) == 8 and len(cfg["BL_FIXED_INCOME"]) == 1
    assert cfg["BL_FIXED_INCOME"][0]["nominale"] == 8000.0  # from config, not the CSV
    assert cfg["TICKER_MONETARI"] == ["XEON.DE"]
    assert set(cfg["BL_ETF_BOUNDS"]) == set(cfg["ISIN_TO_YF"].values())
    assert cfg["MAG7_REGEX"].startswith("^(APPLE")


def test_meta_and_portfolio(reference: dict[str, Any]) -> None:
    meta = reference["meta"]
    assert meta["as_of"] == "2025-06-30"
    assert meta["risk_free_rate"] == meta["bl_rf"] == 0.035
    p = reference["portfolio"]
    assert p["total_value"] == 124000.0
    assert sum(p["etf_values"].values()) + sum(p["bond_values"].values()) + p["cash"] == APPROX(
        p["total_value"]
    )
    assert len(p["etf_values"]) == 8 and len(p["bond_values"]) == 1 and p["unknown"] == []
    assert sum(reference["current_weights"].values()) == APPROX(1.0)


def test_optimiser_weights_are_feasible(reference: dict[str, Any]) -> None:
    bounds = reference["bounds"]
    for section in ("mean_variance", "black_litterman"):
        w = reference[section]["weights"]
        assert sum(w.values()) == APPROX(1.0, abs=1e-4)
        for t, x in w.items():
            lo, hi = bounds[t]
            assert lo - 1e-5 <= x <= hi + 1e-5, (section, t, x)  # weights rounded to 5 decimals
        ret, vol, sharpe = reference[section]["performance"]
        assert vol > 0 and sharpe == APPROX((ret - 0.035) / vol, rel=1e-9)
    sm = reference["section_metrics"]["Black-Litterman"]
    assert sm["mv_sharpe"] == reference["mean_variance"]["performance"][2]
    assert sm["bl_sharpe"] == reference["black_litterman"]["performance"][2]
    assert sm["bl_scost_prior"] == reference["black_litterman"]["max_deviation_from_prior"]
    assert reference["black_litterman"]["inert_views"] == ["QDVE.DE-EUNL.DE"]
    assert sum(reference["black_litterman"]["prior_weights"]["values"]) == APPROX(1.0)


def test_covariance_is_symmetric_positive(reference: dict[str, Any]) -> None:
    for section in ("mean_variance", "risk", "frontier"):
        cov = reference[section]["cov"]
        n = len(cov["columns"])
        for i in range(n):
            assert cov["data"][i][i] > 0
            for j in range(n):
                assert cov["data"][i][j] == APPROX(cov["data"][j][i], rel=1e-12)


def test_fixed_income(reference: dict[str, Any]) -> None:
    bonds = reference["fixed_income"]["bonds"]
    assert len(bonds) == 1
    b = bonds[0]
    assert b["cash_flows"][-1][0] == "2027-06-13"
    assert b["accrued"] > 0 and b["dirty_price"] == APPROX(b["value"] + b["accrued"])
    assert 0 < b["ytm"] < 0.1 and 0 < b["modified_duration"] < 2.0
    assert b["price_change_100bps"] == APPROX(-b["modified_duration"] * 0.01)
    extra = {c["bond"]["isin"]: c for c in reference["fixed_income"]["extra_cases"]}
    assert len(extra["ZC-TEST"]["cash_flows"]) == 1 and extra["ZC-TEST"]["accrued"] == 0.0
    assert extra["MATURED-TEST"]["ytm"] == 0.0 and extra["MATURED-TEST"]["cash_flows"] == []
    assert len(extra["FIX-TEST"]["cash_flows"]) == 11  # semi-annual to Sep 2030
    assert extra["FIX-Q-TEST"]["cash_flows"][0][0] == "2025-08-15"


def test_monte_carlo(reference: dict[str, Any]) -> None:
    mc = reference["monte_carlo"]
    assert mc["equity_value"] + mc["fixed_income_value"] < mc["total"]  # cash excluded
    for label, s in mc["simulations"].items():
        pct = [s["percentiles"][k] for k in ("5", "10", "25", "50", "75", "90", "95")]
        assert pct == sorted(pct), label
        assert s["cvar5"] <= s["percentiles"]["5"]
        assert 0 <= s["prob_below_invested"] <= 1
        assert s["trajectories"]["shape"][1] == 120
    m = reference["section_metrics"]["Monte Carlo"]
    mv = mc["simulations"]["multivariate"]
    assert m["p50_mv"] == mv["percentiles"]["50"] and m["cvar5_mv"] == mv["cvar5"]
    assert m["prob_sotto_capitale"] == mv["prob_below_invested"]
    assert mc["rebalance_steps"] == list(range(11, 119, 12))  # v4.10: t - 1
    assert len(mc["multivariate_params"]["asset_order"]) == 8


def test_stress(reference: dict[str, Any]) -> None:
    st = reference["stress"]
    rows = st["historical_results"] + st["parametric_results"]
    assert len(rows) == 5
    worst = min(r["Perdita %"] for r in rows)
    assert worst == reference["section_metrics"]["Stress Test"]["peggiore_pct"]
    assert st["betas"]["XEON.DE"] == 0.0 and all(
        0 < v < 2 for t, v in st["betas"].items() if t != "XEON.DE"
    )
    for scen, by_ticker in st["replay"].items():
        assert by_ticker["XEON.DE"] == [0.0, "monetario"], scen
        assert all(src != "n.d." for _, src in by_ticker.values()), scen
    assert st["uncovered"] == {}
    assert st["replay"]["Crisi finanziaria 2008"]["EUNL.DE"][1] == "proxy:IOO"


def test_risk_decomposition(reference: dict[str, Any]) -> None:
    rk = reference["risk"]
    rows = frame(rk["decomposition"])
    assert sum(r["Pct_rischio"] for r in rows) == APPROX(1.0, rel=1e-9)
    assert sum(r["CCTR"] for r in rows) == APPROX(rk["portfolio_vol"], rel=1e-9)
    assert sum(r["Peso_cap"] for r in rows) == APPROX(1.0)
    m = reference["section_metrics"]["Risk Decomposition"]
    assert m["vol_equity"] == rk["portfolio_vol"] and m["enb"] == rk["diversification"]["enb"]
    assert m["max_dd_port"] == rk["drawdown_portfolio"]["max_dd"]
    assert rk["bond_effect"]["total_vol"] < rk["bond_effect"]["equity_vol"]
    assert set(rk["rolling"]) == {"12", "36", "60"}


def test_currency_and_factors(reference: dict[str, Any]) -> None:
    cur = reference["currency"]
    total = reference["portfolio"]["total_value"]
    assert cur["metrics"]["usd_pct"] == APPROX(cur["exposure"]["USD"] / total, rel=1e-12)
    assert cur["metrics"]["eur_pct"] == APPROX(cur["exposure"]["EUR"] / total, rel=1e-12)
    assert set(reference["factors"]["factor_beta"]) == {
        "Value",
        "Growth",
        "Momentum",
        "Quality",
        "Size",
        "Low Volatility",
    }


def test_lookthrough_and_overlap(reference: dict[str, Any]) -> None:
    lt = reference["lookthrough"]
    total = reference["portfolio"]["total_value"]
    c = reference["section_metrics"]["Concentrazione"]
    companies = frame(lt["by_company"])
    assert companies == sorted(companies, key=lambda r: -r["Valore"])
    assert sum(r["Valore"] for r in companies[:10]) / total == APPROX(c["peso_top10"], rel=1e-12)
    assert sum(r["Valore"] for r in companies if r["mag7"]) / total == APPROX(
        c["peso_mag7"], rel=1e-12
    )
    names = {r["Azienda"] for r in companies}
    assert "Alphabet Inc" in names and "Sumitomo Metal Mining" in names
    assert not any(n.lower().startswith("ishares") for n in names)  # internal ETF reclassified
    cov = frame(lt["coverage"])
    assert {r["ETF"] for r in cov} == set(reference["portfolio"]["etf_values"]) - {"XEON.DE"}
    partial = [r for r in cov if r["coperto"] < 0.95]
    assert [r["ETF"] for r in partial] == ["QDVE.DE"]
    pairs = frame(lt["overlap_pairs"])
    assert pairs[0]["q_min"] == c["overlap_max"] == 1.0
    assert {pairs[0]["A"], pairs[0]["B"]} == {"EUNL.DE", "SXR8.DE"}
    for p in pairs:
        assert p["eur"] <= min(p["val_a"], p["val_b"]) + 1e-9
        assert p["nome_a"] >= p["q_a"] - 1e-12 and p["nome_b"] >= p["q_b"] - 1e-12
    assert lt["overlap_summary"]["quota_multi"] == c["overlap_quota_multi"]
    for g in lt["venn_geometry"]:
        assert abs(g["r_a"] - g["r_b"]) - 1e-9 <= g["distance"] <= g["r_a"] + g["r_b"] + 1e-9
    hx = lt["highlight_examples"]
    assert hx["APPLE INC"] and hx["Apple Inc."] and hx["META PLATFORMS INC CLASS A"]
    assert not hx["APPLE HOSPITALITY REIT INC"] and not hx["SUMITOMO METAL MINING"]
    assert not hx["METAWATER"] and not hx["AMAZONIA"]
    ck = lt["company_key_examples"]
    assert ck["ALPHABET INC CLASS A"] == ck["Alphabet Inc. C"] == "ALPHABET"


def test_frontier(reference: dict[str, Any]) -> None:
    fr = reference["frontier"]
    m = reference["section_metrics"]["Efficient Frontier"]
    assert fr["current"]["sharpe"] == m["my_sharpe"]
    assert fr["max_sharpe"]["sharpe"] == m["maxsharpe_sharpe"]
    assert fr["max_sharpe"]["sharpe"] == APPROX(
        reference["mean_variance"]["performance"][2], rel=1e-9
    )
    assert fr["min_vol"]["vol"] <= fr["current"]["vol"]
    vols, rets = fr["frontier_points"]
    assert len(vols) == len(rets) >= 30
    assert fr["cloud"]["n"] == 100_000
    names = [s["name"] for s in fr["scenarios"]]
    assert "Missing ticker (skipped)" in names
    skipped = next(s for s in fr["scenarios"] if "skipped" in s)
    assert "ZZZZ.DE" in skipped["skipped"]


def test_conclusions(reference: dict[str, Any]) -> None:
    c = reference["conclusions"]
    assert c["strengths"] and c["issues"] and c["notes"]
    assert any("Effective Number of Bets" in s for s in c["issues"])
    assert any("sovrapposti" in s for s in c["issues"])
