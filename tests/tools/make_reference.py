"""Run the scrubbed legacy script under the reference scenario and dump the
reference numbers.

Usage (from the repository root, inside the dev environment)::

    python -m tests.tools.make_reference --out tests/fixtures/reference.json
    python -m tests.tools.make_reference --check        # end-to-end run only

The dump calls the legacy building blocks in the same order as its ``main``
(the legacy caches every download, so repeated calls see identical inputs)
and records both the metrics each section returns and the intermediate
objects the port must reproduce. Nothing is recomputed here except the
blend formula of ``_bl_perf_totale`` and the currency aggregation of
``run_currency_exposure``, which the legacy only prints.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import platform
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from portfolio_analyzer.testing.legacy_runner import legacy_session, load_legacy
from portfolio_analyzer.testing.scenario import reference_scenario
from tests.tools.legacy_synthetic_config import (
    SYNTHETIC_MODEL_CONFIG_OVERRIDES,
    SYNTHETIC_PORTFOLIO_CONFIG,
)

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy" / "portfolio_full_suite_analysis.py"
CSV = ROOT / "examples" / "example_portfolio.csv"
DEFAULT_OUT = ROOT / "tests" / "fixtures" / "reference.json"

SECTION_TITLES = (
    "Black-Litterman",
    "Monte Carlo",
    "Stress Test",
    "Risk Decomposition",
    "Currency Exposure",
    "Factor Exposure",
    "Concentrazione",
    "Efficient Frontier",
)


# ----------------------------------------------------------------- end-to-end
def load(legacy: Path, holdings: Path) -> ModuleType:
    """Load a legacy script. The default is the scrubbed v4.6 copy; any other
    script is assumed to hold a real portfolio, so its ``PORTFOLIO_CONFIG`` is
    replaced by the synthetic one (the file itself is never modified)."""
    if legacy == LEGACY:
        return load_legacy(legacy, holdings)
    module = load_legacy(legacy, holdings, config_block=SYNTHETIC_PORTFOLIO_CONFIG)
    module.MODEL_CONFIG.update(SYNTHETIC_MODEL_CONFIG_OVERRIDES)
    return module


def run_legacy_main(workdir: Path, legacy: Path = LEGACY) -> tuple[str, str]:
    """Return ``(stdout, pdf_path)`` of a full legacy run in ``workdir``."""
    holdings = workdir / "holdings"
    holdings.mkdir()
    module = load(legacy, holdings)
    scenario = reference_scenario()
    with legacy_session(module, scenario, workdir) as out:
        pdf = module.main(str(CSV))
    return out.getvalue(), str(workdir / pdf)


def check_output(text: str) -> list[str]:
    """Problems found in a legacy run transcript (empty list = clean)."""
    problems = [line for line in text.splitlines() if "[ERRORE" in line]
    for i, title in enumerate(SECTION_TITLES, 1):
        if f"ESECUZIONE {i}/{len(SECTION_TITLES)}: {title}" not in text:
            problems.append(f"section {i} ({title}) not executed")
    if "SEZIONE CONCLUSIVA AUTOMATICA" not in text:
        problems.append("conclusions missing")
    if "PDF generato" not in text:
        problems.append("PDF not generated")
    return problems


# ----------------------------------------------------------------- serialisation
def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas / date objects into JSON values.
    Floats keep full precision; NaN becomes ``null``."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return {
            "index": to_jsonable(list(obj.index)),
            "columns": [str(c) for c in obj.columns],
            "data": to_jsonable(obj.to_numpy().tolist()),
        }
    if isinstance(obj, pd.Series):
        return {"index": to_jsonable(list(obj.index)), "values": to_jsonable(obj.tolist())}
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.strftime("%Y-%m-%d") if obj.time() == datetime.min.time() else obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, pd.Period):
        return str(obj)
    return obj


def series_summary(s: pd.Series) -> dict[str, Any]:
    v = s.to_numpy(dtype=float)
    return {
        "n": len(s),
        "first_date": to_jsonable(s.index[0]),
        "last_date": to_jsonable(s.index[-1]),
        "sum": float(v.sum()),
        "sum_sq": float((v * v).sum()),
        "head": v[:5].tolist(),
        "tail": v[-5:].tolist(),
    }


def panel_summary(px: pd.DataFrame) -> dict[str, Any]:
    return {c: series_summary(px[c]) for c in px.columns}


def cloud_summary(results: np.ndarray) -> dict[str, Any]:
    return {
        "n": int(results.shape[1]),
        "head": results[:, :10].tolist(),
        "mean": results.mean(axis=1).tolist(),
        "std": results.std(axis=1).tolist(),
        "min": results.min(axis=1).tolist(),
        "max": results.max(axis=1).tolist(),
    }


def traj_summary(traj: np.ndarray, steps_per_year: int) -> dict[str, Any]:
    finals = traj[:, -1]
    years = [1, 3, 5, 10]
    return {
        "shape": list(traj.shape),
        "final_percentiles": {
            str(p): float(np.percentile(finals, p)) for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
        },
        "final_mean": float(finals.mean()),
        "path_percentiles": {
            str(y): {
                str(p): float(np.percentile(traj[:, y * steps_per_year - 1], p))
                for p in (5, 50, 95)
            }
            for y in years
            if y * steps_per_year <= traj.shape[1]
        },
        "first_paths": traj[:3, :].tolist(),
    }


# ----------------------------------------------------------------- reference
def run_sections(module: ModuleType, ctx: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run every ``run_*`` like ``main`` does; return their metrics dicts."""
    metrics: dict[str, dict[str, Any]] = {}
    for title, fn in module.ANALISI:
        ret = fn(ctx)
        figs, m = module._normalizza_ritorno(ret)
        for f in figs:
            plt.close(f)
        metrics[title] = m
    return metrics


def bond_case(module: ModuleType, bond: dict[str, Any]) -> dict[str, Any]:
    # v4.10 prices bonds at the T+2 settlement date; v4.6 at the CSV date.
    settle = getattr(module, "data_regolamento_bond", module.date.today)
    today = settle()
    flows, accrued = module._flussi_bond(bond, today)
    ytm = module.calcola_rendimento_annuo(bond)
    dur = module.calcola_duration(bond)
    out = {
        "bond": dict(bond.items()),
        "as_of": today,
        "cash_flows": [[d, c] for d, c in flows],
        "accrued": accrued,
        "dirty_price": bond["valore_attuale"] + accrued,
        "ytm": ytm,
        "modified_duration": dur,
        "price_change_100bps": module._st_perdita_bond({"duration_calc": dur}, 100),
    }
    return out


def blend(
    module: ModuleType,
    etf_perf: tuple[float, float, float],
    bonds: list[dict[str, Any]],
    total: float,
    equity_share: float,
) -> dict[str, float]:
    """The arithmetic of ``_bl_perf_totale`` (the legacy only prints it)."""
    value_fi = sum(b["valore_attuale"] for b in bonds)
    share_fi = value_fi / total
    ret_etf, vol_etf, _ = etf_perf
    ret_fi = (
        (sum(b["ytm"] * b["valore_attuale"] for b in bonds) / value_fi) if value_fi > 0 else 0.0
    )
    vol_fi = (
        (sum(b["vol"] * b["valore_attuale"] for b in bonds) / value_fi) if value_fi > 0 else 0.0
    )
    share_cash = max(0.0, 1.0 - equity_share - share_fi)
    ret_tot = ret_etf * equity_share + ret_fi * share_fi
    vol_tot = float(np.sqrt((equity_share * vol_etf) ** 2 + (share_fi * vol_fi) ** 2))
    sharpe = (ret_tot - module.RISK_FREE) / vol_tot if vol_tot > 0 else 0.0
    return {
        "fixed_income_share": share_fi,
        "fixed_income_return": ret_fi,
        "fixed_income_vol": vol_fi,
        "cash_share": share_cash,
        "expected_return": ret_tot,
        "expected_vol": vol_tot,
        "sharpe": sharpe,
    }


def currency_exposure(module: ModuleType, ctx: dict[str, Any]) -> dict[str, float]:
    """The aggregation loop of ``run_currency_exposure`` (only printed there)."""
    cur_map, _ = module.carica_currency_map()
    exposure: dict[str, float] = {}
    for t, v in ctx["etf_vals"].items():
        for ccy, q in (cur_map.get(t) or {}).items():
            exposure[ccy] = exposure.get(ccy, 0.0) + v * q
    for v in ctx["bond_vals"].values():
        exposure["EUR"] = exposure.get("EUR", 0.0) + v
    return {k: v for k, v in exposure.items() if abs(v) > 0.5}


def build_reference(module: ModuleType, ctx: dict[str, Any]) -> dict[str, Any]:
    m = module
    ref: dict[str, Any] = {}
    section_metrics = run_sections(m, ctx)
    ref["section_metrics"] = section_metrics

    # --- portfolio ---------------------------------------------------------
    ref["portfolio"] = {
        "etf_positions": ctx["etf_quote"],
        "etf_values": ctx["etf_vals"],
        "bond_values": ctx["bond_vals"],
        "bond_prices": ctx["bond_prezzi"],
        "total_value": ctx["valore_totale"],
        "cash": ctx["liquidita"],
        "extraction_date": ctx["data_estrazione"],
        "unknown": ctx["ignoti"],
    }
    tickers = list(ctx["etf_quote"].keys())
    etf_vals = ctx["etf_vals"]
    bond_vals = ctx["bond_vals"]
    total = ctx["valore_totale"]
    etf_tot = sum(etf_vals.values())
    equity_share = etf_tot / total
    bounds = m.calcola_vincoli(tickers, etf_vals)
    ref["bounds"] = bounds
    ref["current_weights"] = {t: v / etf_tot for t, v in etf_vals.items()}

    # --- prices --------------------------------------------------------------
    years = m.MODEL_CONFIG["mv_finestra_anni"]
    px_model = m.prezzi_modello(tickers, anni=years)
    px_est, freq = m.ricampiona_per_stima(px_model)
    px_full = m.prezzi_modello(tickers, anni=None)
    px_full_est, _ = m.ricampiona_per_stima(px_full)
    px_monthly, monthly_sources = m.prepara_prezzi_estesi(
        tickers,
        interval="1mo",
        min_mesi_diretto=m.MODEL_CONFIG["estensione_min_mesi_diretto"],
        usa_estensione=True,
    )
    _, daily_sources = m.prepara_prezzi_estesi(
        tickers,
        interval="1d",
        min_mesi_diretto=m.MODEL_CONFIG["estensione_min_mesi_diretto"],
        usa_estensione=True,
    )
    direct_sector = m.scarica_serie_singola("QDVE.DE", period="max", interval="1d")
    fx_daily = m.cambio_eurusd("1d")
    ref["prices"] = {
        "price_source_by_ticker": dict(m._FONTE_PREZZI),
        "yahoo_symbol_used": dict(m._SIMBOLO_USATO),
        "extension_sources_daily": daily_sources,
        "extension_sources_monthly": monthly_sources,
        "model_panel_10y": px_model,
        "estimation_panel_10y_summary": panel_summary(px_est),
        "estimation_frequency": freq,
        "full_panel": px_full,
        "full_estimation_panel_summary": panel_summary(px_full_est),
        "monthly_panel": px_monthly[tickers],
        "sector_direct_cleaned_series": direct_sector,
        "fx_eurusd_summary": series_summary(fx_daily),
        "fx_eurusd_monthly": m.cambio_eurusd("1mo"),
    }

    # --- fixed income --------------------------------------------------------
    bonds = m._bl_riconcilia_bond(bond_vals)
    ref["fixed_income"] = {
        "bonds": [
            {
                "isin": b["isin"],
                "name": b["nome"],
                "value": b["valore_attuale"],
                "ytm": b["ytm"],
                "modified_duration": b["duration_calc"],
                "vol": b["vol"],
                **{k: v for k, v in bond_case(m, b).items() if k not in ("bond",)},
            }
            for b in bonds
        ],
        "extra_cases": [
            bond_case(
                m,
                {
                    "isin": "ZC-TEST",
                    "nome": "ZERO COUPON",
                    "tipo": "BOT",
                    "nominale": 5000.0,
                    "scadenza": m.date(2026, 3, 31),
                    "cedola_pct": 0.0,
                    "valore_attuale": 4880.0,
                },
            ),
            bond_case(
                m,
                {
                    "isin": "FIX-TEST",
                    "nome": "FIXED 3.5",
                    "tipo": "BTP",
                    "nominale": 5000.0,
                    "scadenza": m.date(2030, 9, 1),
                    "cedola_pct": 3.5,
                    "valore_attuale": 5120.0,
                },
            ),
            bond_case(
                m,
                {
                    "isin": "FIX-Q-TEST",
                    "nome": "FIXED 2.0 QUARTERLY",
                    "tipo": "BTP",
                    "nominale": 2000.0,
                    "scadenza": m.date(2028, 2, 15),
                    "cedola_pct": 2.0,
                    "cedola_freq": 4,
                    "godimento": m.date(2023, 2, 15),
                    "valore_attuale": 1950.0,
                },
            ),
            bond_case(
                m,
                {
                    "isin": "MATURED-TEST",
                    "nome": "MATURED",
                    "tipo": "BTP",
                    "nominale": 1000.0,
                    "scadenza": m.date(2024, 1, 1),
                    "cedola_pct": 1.0,
                    "valore_attuale": 1000.0,
                },
            ),
        ],
    }

    # --- mean-variance / black-litterman ------------------------------------
    mu_mv = m.stima_mu_attesi(px_est, freq)
    cov_mv = m.covarianza_lw(px_est, freq)
    mv_w, mv_p, mv_method, _ = m._bl_ottimizza_mv(px_est, bounds, freq)
    views = m.carica_views_bl()
    val_att = m._bl_valori_attuali(ctx["etf_quote"])
    bl_w, bl_p, bl_method, mu_bl, pi, w_prior, diagn = m._bl_ottimizza(
        px_est, bounds, val_att, views, freq
    )
    inert = m._bl_stampa_diagnostica(diagn)
    corners = m._mv_avviso_angoli(mv_w, bounds, list(px_est.columns))
    nt_w, nt_p, nt_tax, nt_w0 = m._mv_netto_tasse(
        px_est, bounds, freq, ctx["etf_quote"], ctx["etf_vals"]
    )
    gains = m.plusvalenza_per_euro(ctx["etf_quote"], ctx["etf_vals"])
    corr = px_est.pct_change().dropna().corr()
    ref["mean_variance"] = {
        "mu": mu_mv,
        "cov": cov_mv,
        "weights": dict(mv_w),
        "performance": list(mv_p),
        "method": mv_method,
        "blend": blend(m, mv_p, bonds, total, equity_share),
        "corners": corners,
        "net_of_tax": {
            "weights": dict(nt_w),
            "performance": list(nt_p),
            "tax_due": nt_tax,
            "current_weights": dict(zip(px_est.columns, nt_w0.tolist(), strict=True)),
            "gain_per_euro": gains,
            "tax_rates": {t: m.aliquota(t) for t in px_est.columns},
        },
    }
    ref["black_litterman"] = {
        "views": views,
        "current_values": val_att,
        "prior_weights": w_prior,
        "pi": pi,
        "mu_bl": mu_bl,
        "weights": dict(bl_w),
        "performance": list(bl_p),
        "method": bl_method,
        "diagnostics": diagn,
        "inert_views": inert,
        "max_deviation_from_prior": max(abs(bl_w.get(t, 0) - w_prior.get(t, 0)) for t in tickers),
        "blend": blend(m, bl_p, bonds, total, equity_share),
        "correlation": corr,
    }

    # --- monte carlo ---------------------------------------------------------
    V0_eq, V0_fi = etf_tot, sum(bond_vals.values())
    bonds_by_isin = m._bond_per_isin(bond_vals)
    ret_fi = (
        sum(bonds_by_isin[i]["ytm"] * bond_vals[i] for i in bond_vals) / V0_fi if V0_fi else 0.0
    )
    vol_fi = (
        sum(bonds_by_isin[i]["vol"] * bond_vals[i] for i in bond_vals) / V0_fi if V0_fi else 0.0
    )
    port_rets, mu_eq, sig_eq, multivar = m._mc_stima_parametri(etf_vals)
    n_steps = m.MC_ORIZZONTE_ANNI * m.MC_STEP_PER_ANNO
    invested = total + m.MC_VERSAMENTO * n_steps
    traj_gbm = m._mc_simula_gbm(V0_eq, V0_fi, mu_eq, sig_eq, ret_fi, vol_fi, m.MC_VERSAMENTO)
    mkt = m._mc_storia_mercato()
    traj_bs = m._mc_simula_bootstrap(
        V0_eq, V0_fi, port_rets, ret_fi, vol_fi, m.MC_VERSAMENTO, mu_eq, sig_eq, mkt
    )
    traj_mv = m._mc_simula_multivariata(
        V0_eq, V0_fi, multivar, ret_fi, vol_fi, m.MC_VERSAMENTO, m.MC_RIBILANCIAMENTO
    )
    # v4.10 keeps the total-minus-positions difference constant in every path.
    residual = total - V0_eq - V0_fi
    summaries = {}
    for label, traj in (("gbm", traj_gbm), ("bootstrap", traj_bs), ("multivariate", traj_mv)):
        traj = traj + residual
        res = m._mc_riassumi(traj, total, invested, label)
        summaries[label] = {
            "percentiles": {str(k): v for k, v in res["pct"].items()},
            "median_cagr": res["cagr"],
            "cvar5": res["cvar5"],
            "prob_below_invested": float((traj[:, -1] < invested).mean()),
            "prob_doubling": float((traj[:, -1] > 2 * total).mean()),
            "trajectories": traj_summary(traj, m.MC_STEP_PER_ANNO),
        }
    var_h, cvar_h = m._cvar_historic(port_rets)
    var_p, cvar_p = m._cvar_parametric(mu_eq / 12, sig_eq / math.sqrt(12))
    ref["monte_carlo"] = {
        "equity_value": V0_eq,
        "fixed_income_value": V0_fi,
        "total": total,
        "residual": residual,
        "fixed_income_return": ret_fi,
        "fixed_income_vol": vol_fi,
        "portfolio_monthly_returns": port_rets,
        "mu_equity": mu_eq,
        "sigma_equity": sig_eq,
        "multivariate_params": multivar,
        "market_history_len": None if mkt is None else len(mkt),
        "market_history_head": None if mkt is None else list(mkt[:5]),
        "rebalancing": m.MC_RIBILANCIAMENTO,
        "rebalance_steps": sorted(m._mc_passi_ribilanciamento(m.MC_RIBILANCIAMENTO)),
        "invested_capital": invested,
        "simulations": summaries,
        "cvar_historic_monthly": [var_h, cvar_h],
        "cvar_parametric_monthly": [var_p, cvar_p],
    }

    # --- stress --------------------------------------------------------------
    replay = m._st_replay_storico(tickers)
    hist_rows = m._st_esegui_storici(replay, etf_vals, bond_vals, total, bonds_by_isin)
    betas = m._st_stima_beta(tickers)
    param_rows = m._st_esegui_parametrici(etf_vals, bond_vals, betas, total, bonds_by_isin)
    with contextlib.redirect_stdout(io.StringIO()):
        uncovered = m._st_stampa_fonti(replay, etf_vals)
    factors_est = {}
    for scen_name, scen in m.ST_SCENARI_PARAMETRICI.items():
        if scen.get("fattore"):
            gam, bf = m._st_stima_fattore(tickers, scen["fattore"]["ticker"])
            factors_est[scen_name] = {"gamma": gam, "factor_beta": bf}
    ref["stress"] = {
        "historical_scenarios": m.ST_SCENARI_STORICI,
        "parametric_scenarios": m.ST_SCENARI_PARAMETRICI,
        "replay": {s: {t: list(v) for t, v in d.items()} for s, d in replay.items()},
        "betas": betas,
        "factor_sensitivities": factors_est,
        "historical_results": hist_rows,
        "parametric_results": param_rows,
        "uncovered": {k: [v[0], v[1]] for k, v in uncovered.items()},
    }

    # --- risk ----------------------------------------------------------------
    cov_full = m._rd_covarianza(px_full)
    df_rd, vol_p, w_rd, vol_sa = m._rd_decomponi(cov_full, etf_vals)
    div = m._rd_diversificazione(df_rd, w_rd, vol_sa, vol_p)
    bond_eff = m._rd_effetto_bond(vol_p, etf_tot, bond_vals, total)
    dd_df, dd_port, port_val = m._rd_drawdown_analysis(px_full, etf_vals)
    rolling, _port_rets_daily = m._rd_rolling_metrics(port_val)
    ref["risk"] = {
        "cov": cov_full,
        "decomposition": df_rd,
        "portfolio_vol": vol_p,
        "weights": w_rd,
        "asset_vols": vol_sa,
        "diversification": div,
        "bond_effect": bond_effect_dict(bond_eff),
        "drawdown_by_asset": dd_df,
        "drawdown_portfolio": dd_port,
        "portfolio_value_summary": series_summary(port_val),
        "portfolio_value_head": port_val.head(10),
        "portfolio_value_tail": port_val.tail(10),
        "rolling": {str(k): v for k, v in rolling.items()},
        "max_drawdown_of_each_asset": {t: m._max_drawdown(px_full[t]) for t in tickers},
    }

    # --- currency / factors ------------------------------------------------
    ref["currency"] = {
        "exposure": currency_exposure(m, ctx),
        "metrics": section_metrics["Currency Exposure"],
    }
    ref["factors"] = section_metrics["Factor Exposure"]

    # --- look-through --------------------------------------------------------
    rows, coverage = m.costruisci_lookthrough(ctx)
    agg = m.aggrega_per_azienda(rows)
    agg = agg.assign(mag7=agg["Azienda"].map(m._e_mag7))
    base_eq = float(rows["valore_eur"].sum())
    countries = rows.groupby("paese")["valore_eur"].sum().sort_values(ascending=False)
    sectors = (
        rows.assign(settore=rows["settore"].replace({"": "n.d."}))
        .groupby("settore")["valore_eur"]
        .sum()
        .sort_values(ascending=False)
    )
    pairs, per_fund = m.calcola_sovrapposizioni(rows)
    summary = m._ov_riepilogo(rows)
    bench = m.MODEL_CONFIG["bl_benchmark"]
    b = rows[(rows["ETF"] == bench) & (~rows["residuo"])]
    mag7_bench = (
        float(
            b.loc[b["nome"].map(m._e_mag7), "valore_eur"].sum()
            / rows.loc[rows["ETF"] == bench, "valore_eur"].sum()
        )
        if len(b)
        else None
    )
    ref["lookthrough"] = {
        "rows": rows,
        "coverage": coverage,
        "by_company": agg,
        "equity_base": base_eq,
        "by_country": countries,
        "by_sector": sectors,
        "highlight_group_bench_share": mag7_bench,
        "overlap_pairs": pairs,
        "overlap_summary": summary,
        "overlap_values_per_fund": dict(per_fund.items()),
        "venn_geometry": [
            {
                "A": r["A"],
                "B": r["B"],
                "r_a": math.sqrt(r["val_a"] / math.pi),
                "r_b": math.sqrt(r["val_b"] / math.pi),
                "distance": m._ov_distanza(
                    math.sqrt(r["val_a"] / math.pi), math.sqrt(r["val_b"] / math.pi), r["eur"]
                ),
            }
            for _, r in pairs.iterrows()
        ],
        "company_key_examples": {
            n: m._chiave_azienda(n)
            for n in (
                "ALPHABET INC CLASS A",
                "Alphabet Inc. C",
                "META PLATFORMS INC CLASS A",
                "SUMITOMO METAL MINING",
                "APPLE HOSPITALITY REIT INC",
                "BERKSHIRE HATHAWAY INC CLASS B",
                "Procter & Gamble",
                "NOVO NORDISK CLASS B",
                "ISHARES MSCI INDIA UCITS ETF",
            )
        },
        "highlight_examples": {
            n: m._e_mag7(n)
            for n in (
                "APPLE INC",
                "Apple Inc.",
                "APPLE HOSPITALITY REIT INC",
                "META PLATFORMS INC CLASS A",
                "SUMITOMO METAL MINING",
                "METAWATER",
                "ALPHABET INC CLASS C",
                "GOOGLE",
                "TESLA INC",
                "TESLA MOTORS",
                "MICROSOFT CORP",
                "NVIDIA CORP",
                "AMAZON COM INC",
                "AMAZONIA",
            )
        },
    }

    # --- frontier ------------------------------------------------------------
    assets = tickers
    weights = np.array([etf_vals[t] for t in assets], dtype=float)
    weights = weights / weights.sum()
    mean_returns, cov_ef = m._ef_parametri(px_model)
    results = m._ef_nuvola(assets, mean_returns, cov_ef)
    my_ret, my_vol, my_sharpe = m._ef_metriche(weights, mean_returns, cov_ef)
    bounds_list = [bounds[t] for t in assets]
    optima = m._ef_punti_ottimi(mean_returns, cov_ef, bounds_list)
    scenarios = []
    for scen in m.genera_ef_scenari(etf_vals):
        new_vals, info = m._ef_applica_scenario(scen, etf_vals)
        if new_vals is None:
            scenarios.append({"name": scen["nome"], "skipped": info})
            continue
        w = np.array([new_vals[t] for t in assets], dtype=float)
        w = w / w.sum()
        r, v, sh = m._ef_metriche(w, mean_returns, cov_ef)
        gaps = m._scarti_vincoli(assets, w, bounds)
        tax = sum(
            m.tasse_vendita(t, etf_vals[t] - new_vals[t], ctx["etf_quote"], etf_vals)
            for t in etf_vals
            if new_vals[t] < etf_vals[t] - 0.01
        )
        scenarios.append(
            {
                "name": scen["nome"],
                "values": new_vals,
                "weights": w.tolist(),
                "ret": r,
                "vol": v,
                "sharpe": sh,
                "delta_sharpe": sh - my_sharpe,
                "info": info,
                "tax": tax,
                "out_of_bounds": bool(gaps),
                "violations": gaps,
            }
        )
    ref["frontier"] = {
        "mu": mean_returns,
        "cov": cov_ef,
        "current": {"weights": weights.tolist(), "ret": my_ret, "vol": my_vol, "sharpe": my_sharpe},
        "min_vol": optima.get("min_vol"),
        "max_sharpe": optima.get("max_sharpe"),
        "frontier_points": [optima["frontiera"][0].tolist(), optima["frontiera"][1].tolist()],
        "max_feasible_return": m._max_rendimento_fattibile(mean_returns.values, bounds_list),
        "cloud": cloud_summary(results),
        "scenarios": scenarios,
    }

    # --- conclusions ---------------------------------------------------------
    merged: dict[str, Any] = {}
    for d in section_metrics.values():
        merged.update(d)
    strengths, issues, notes = m._motore_regole(merged)
    ref["conclusions"] = {
        "merged_metrics": merged,
        "strengths": strengths,
        "issues": issues,
        "notes": notes,
    }
    return ref


def bond_effect_dict(d: dict[str, float]) -> dict[str, float]:
    return {
        "equity_share": d["quota_eq"],
        "bond_share": d["quota_bond"],
        "bond_vol": d["vol_bond"],
        "equity_vol": d["vol_equity"],
        "total_vol": d["vol_tot"],
    }


INPUT_FILES = (
    "examples/example_portfolio.csv",
    "legacy/portfolio_full_suite_analysis.py",
    "src/portfolio_analyzer/testing/synthetic.py",
    "src/portfolio_analyzer/testing/universe.py",
    "src/portfolio_analyzer/testing/scenario.py",
    "src/portfolio_analyzer/testing/fakes.py",
    "src/portfolio_analyzer/testing/issuer_fakes.py",
    "src/portfolio_analyzer/testing/holdings_universe.py",
)


def input_digests() -> dict[str, str]:
    """SHA-256 of every input the fixture depends on that exists locally
    (provenance guard). ``legacy/`` is never committed, so on a clean
    checkout its digest is simply absent."""
    import hashlib

    return {
        rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        for rel in INPUT_FILES
        if (ROOT / rel).exists()
    }


def legacy_config(module: ModuleType) -> dict[str, Any]:
    """The legacy PORTFOLIO_CONFIG, so the YAML config can be checked against
    it field by field after ``legacy/`` is deleted."""
    names = (
        "ISIN_TO_YF",
        "TICKER_ALTERNATIVI",
        "ISIN_SCONOSCIUTO_BLOCCA",
        "BL_ETF_BOUNDS",
        "BL_VIEWS",
        "BL_FIXED_INCOME",
        "PROXY_LUNGO",
        "PROXY_LUNGO_FALLBACK",
        "BETA_FALLBACK",
        "VALUTA_PROXY",
        "TICKER_MONETARI",
        "CURRENCY_MAP",
        "CURRENCY_AFFIDABILITA",
        "HOLDINGS_FONTI",
        "EF_NUCLEO",
        "EF_SCENARI",
        "ALIQUOTE_FISCALI",
        "ST_SCENARI_STORICI",
        "ST_SCENARI_PARAMETRICI",
        "ST_MARKET_PROXY",
        "FACTOR_PROXY",
        "FACTOR_MARKET_PROXY",
        "MAG7",
        "VINCOLI_MODALITA",
        "VINCOLI_DELTA_PP",
        "RD_INTERVALLO",
    )
    # EF_NUCLEO / ALIQUOTE_FISCALI exist from v4.9/v4.10 on.
    out = {n: getattr(module, n, None) for n in names}
    out["MAG7_REGEX"] = module._MAG7_RE.pattern
    out["TICKER_MONETARI"] = sorted(module.TICKER_MONETARI)
    out["MAG7"] = sorted(module.MAG7)
    return out


def meta(module: ModuleType, scenario_as_of: date) -> dict[str, Any]:
    import pypfopt
    import scipy

    return {
        "as_of": scenario_as_of,
        "input_sha256": input_digests(),
        "generated_by": "tests/tools/make_reference.py",
        "legacy_script": "legacy/portfolio_full_suite_analysis.py (v4.6, scrubbed)",
        "portfolio_csv": "examples/example_portfolio.csv",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pypfopt": pypfopt.__version__,
        "model_config": {
            k: v
            for k, v in module.MODEL_CONFIG.items()
            if k not in ("holdings_dir", "cartella_drive")
        },
        "risk_free_rate": module.RISK_FREE,
        "bl_rf": module.BL_RF,
    }


def make_reference(out: Path, legacy: Path = LEGACY) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        holdings = workdir / "holdings"
        holdings.mkdir()
        module = load(legacy, holdings)
        scenario = reference_scenario()
        with legacy_session(module, scenario, workdir):
            module._valida_config()
            ctx = module.carica_csv_directa(str(CSV))
            ref = build_reference(module, ctx)
            # v4.10: one measured yield per money-market fund (cached by the legacy)
            yields = {
                t: module.rendimento_monetario(t, verbose=False)
                for t in sorted(module.TICKER_MONETARI)
                if hasattr(module, "rendimento_monetario")
            }
            ref = {
                "meta": meta(module, scenario.as_of),
                "legacy_config": legacy_config(module),
                **ref,
                "money_market_yields": yields,
            }
    payload = to_jsonable(ref)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, sort_keys=False), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--legacy",
        type=Path,
        default=LEGACY,
        help="legacy script to run (default: the scrubbed v4.6 copy); any other script has "
        "its PORTFOLIO_CONFIG replaced by the synthetic one",
    )
    parser.add_argument("--check", action="store_true", help="end-to-end run only, no dump")
    parser.add_argument("--transcript", type=Path, help="save the end-to-end transcript here")
    args = parser.parse_args(argv)
    if args.check or args.transcript:
        with tempfile.TemporaryDirectory() as tmp:
            text, pdf = run_legacy_main(Path(tmp), args.legacy)
            if args.transcript:
                args.transcript.write_text(text, encoding="utf-8")
            problems = check_output(text)
            print(f"legacy run: {len(text.splitlines())} lines, pdf {Path(pdf).name}")
        for p in problems:
            print("PROBLEM:", p)
        if problems or args.check:
            return 1 if problems else 0
    payload = make_reference(args.out, args.legacy)
    print(
        f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB, "
        f"{len(payload)} top-level sections)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
