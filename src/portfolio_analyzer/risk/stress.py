"""Historical replay and parametric stress scenarios (legacy
``_st_variazione_periodo``, ``_serie_copre_inizio``, ``_st_replay_storico``,
``_st_stampa_fonti``, ``_st_stima_beta``, ``_st_perdita_bond``,
``_st_esegui_storici``, ``_st_esegui_parametrici``).

Architectural note: the legacy versions of ``_st_replay_storico`` and
``_st_stima_beta`` call ``scarica_serie_singola``/``serie_in_eur`` themselves
to fetch the price series they need. This module never does that (see
``ARCHITECTURE.md`` §2 rule 3: computation is pure, it never downloads). The
functions here take already-fetched series as plain arguments; the caller
(e.g. using ``prices.panel.SeriesFetcher``) is responsible for building
``candidates``/``proxy_series``/``fallback_series``/``market_series``. This
is a refactor of the call boundary only: every number computed here from a
given set of input series is identical to what the legacy computes from the
same series.

``price_change_for_shock`` duplicates
``portfolio_analyzer.fixed_income.duration.price_change_for_shock`` (a
one-line formula) rather than importing it: this is a deliberate decoupling
between the ``fixed_income`` and ``risk`` units for parallel development.
The integrator may later decide to make this module import the canonical
version instead.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, cast

import numpy as np
import pandas as pd

from portfolio_analyzer.config.models import HistoricalScenario, ParametricScenario
from portfolio_analyzer.diagnostics import Diagnostics

__all__ = [
    "FactorSensitivities",
    "StressResult",
    "covers_start",
    "estimate_betas",
    "estimate_factor_sensitivities",
    "historical_replay",
    "period_change",
    "price_change_for_shock",
    "run_historical",
    "run_parametric",
    "uncovered_weights",
]

_MIN_WEEKS = 52


def period_change(series: pd.Series, start: date, end: date) -> float | None:
    """Percentage change of a price series between ``start`` and ``end``
    (legacy ``_st_variazione_periodo``); ``None`` when the series has no
    observation on either side, or its first observation in range is not
    strictly positive."""
    s = series.dropna()
    if len(s) == 0:
        return None
    idx = pd.to_datetime(s.index)
    s = pd.Series(s.to_numpy(), index=idx)
    s_start = s[s.index >= pd.Timestamp(start)]
    s_end = s[s.index <= pd.Timestamp(end)]
    if len(s_start) == 0 or len(s_end) == 0:
        return None
    p0 = float(s_start.iloc[0])
    p1 = float(s_end.iloc[-1])
    if p0 <= 0:
        return None
    return p1 / p0 - 1.0


def covers_start(series: pd.Series | None, start: date) -> bool:
    """``True`` if ``series`` has an observation within 10 days before
    ``start`` (legacy ``_serie_copre_inizio``)."""
    if series is None or len(series) == 0:
        return False
    first = pd.to_datetime(series.index).min()
    return bool(first <= pd.Timestamp(start) + pd.Timedelta(days=10))


def historical_replay(
    tickers: Sequence[str],
    candidates: Mapping[str, Sequence[tuple[str, pd.Series | None]]],
    scenarios: Sequence[HistoricalScenario],
    cash_like: Collection[str] = (),
) -> dict[str, dict[str, tuple[float | None, str]]]:
    """For each scenario and each ticker, the real change chosen from the
    first candidate source that both covers the window's start and yields a
    computable change (legacy ``_st_replay_storico``'s selection logic; the
    caller has already fetched ``candidates[ticker]`` = ``[("direct",
    series_or_None), ("proxy:<name>", series_or_None), ...]`` in priority
    order).

    Cash-like tickers get ``(0.0, "cash")`` (English for the legacy
    ``"monetario"``). A ticker with no usable source gets
    ``(None, "n/a")`` (English for the legacy ``"n.d."``).
    """
    results: dict[str, dict[str, tuple[float | None, str]]] = {}
    for scenario in scenarios:
        row: dict[str, tuple[float | None, str]] = {}
        for t in tickers:
            if t in cash_like:
                row[t] = (0.0, "cash")
                continue
            change: float | None = None
            source = "n/a"
            for label, series in candidates.get(t, ()):
                if covers_start(series, scenario.start):
                    assert series is not None
                    change = period_change(series, scenario.start, scenario.end)
                    if change is not None:
                        source = label
                        break
            row[t] = (change, source)
        results[scenario.name] = row
    return results


def uncovered_weights(
    replay: Mapping[str, Mapping[str, tuple[float | None, str]]],
    values: Mapping[str, float],
) -> dict[str, tuple[list[str], float]]:
    """Per scenario, the tickers whose source is ``"n/a"`` and their combined
    share of ``sum(values.values())`` (legacy ``_st_stampa_fonti``'s data
    half). Scenarios with no uncovered ticker are omitted."""
    total = sum(values.values())
    out: dict[str, tuple[list[str], float]] = {}
    for scenario_name, row in replay.items():
        uncovered = [t for t in values if row[t][1] == "n/a"]
        if uncovered:
            share = sum(values[t] for t in uncovered) / total
            out[scenario_name] = (uncovered, share)
    return out


def estimate_betas(
    tickers: Sequence[str],
    market_series: pd.Series | None,
    proxy_series: Mapping[str, pd.Series | None],
    fallback_series: Mapping[str, pd.Series | None],
    beta_fallback: Mapping[str, float],
    cash_like: Collection[str] = (),
    diagnostics: Diagnostics | None = None,
) -> dict[str, float]:
    """Beta of each ticker versus ``market_series`` (legacy
    ``_st_stima_beta``'s computation; the caller has already fetched
    ``market_series`` at 5y/weekly and ``proxy_series[t]``/
    ``fallback_series[t]`` at 5y/weekly for whichever proxy applies to
    ``t``).

    Cash-like tickers get ``beta=0.0``. When ``market_series`` is unusable
    (``None`` or fewer than 52 observations), every non-cash ticker falls
    back to ``beta_fallback[t]`` and a ``stress_market_proxy_unavailable``
    diagnostic is recorded once. Per-ticker fallback (proxy, then fallback
    series, then insufficient overlapping weekly history) records a
    ``stress_beta_fallback`` diagnostic with the ticker in context.
    """
    diag = Diagnostics() if diagnostics is None else diagnostics
    beta: dict[str, float] = {}

    market_ok = market_series is not None and len(market_series) >= _MIN_WEEKS
    mkt: pd.Series | None = None
    if market_ok:
        assert market_series is not None
        mkt = cast(pd.Series, np.log(market_series / market_series.shift(1))).dropna()
        mkt.index = pd.to_datetime(mkt.index).to_period("W")
    else:
        diag.warn(
            "stress_market_proxy_unavailable",
            "Market proxy unavailable for beta estimation; using fallback betas.",
        )

    for t in tickers:
        fb = beta_fallback.get(t, 1.0)
        if t in cash_like:
            beta[t] = 0.0
            continue
        if not market_ok or mkt is None:
            beta[t] = fb
            continue

        s = proxy_series.get(t)
        if s is None or len(s) < _MIN_WEEKS:
            s = fallback_series.get(t)
        if s is None or len(s) < _MIN_WEEKS:
            beta[t] = fb
            diag.warn(
                "stress_beta_fallback",
                f"{t}: proxy history unavailable or too short; using fallback beta.",
                ticker=t,
            )
            continue

        r = cast(pd.Series, np.log(s / s.shift(1))).dropna()
        r.index = pd.to_datetime(r.index).to_period("W")
        pair = pd.concat([r.groupby(level=0).sum(), mkt.groupby(level=0).sum()], axis=1).dropna()
        if len(pair) < _MIN_WEEKS:
            beta[t] = fb
            diag.warn(
                "stress_beta_fallback",
                f"{t}: insufficient overlapping weekly history; using fallback beta.",
                ticker=t,
            )
            continue

        cov_matrix = np.cov(
            pair.iloc[:, 0].to_numpy(dtype=float), pair.iloc[:, 1].to_numpy(dtype=float)
        )
        beta[t] = round(float(cov_matrix[0, 1] / cov_matrix[1, 1]), 3)

    return beta


@dataclass(frozen=True)
class FactorSensitivities:
    """Result of :func:`estimate_factor_sensitivities`: ``gamma[t]`` is the
    sensitivity of ``t`` to the factor purged of the market, ``factor_beta``
    the factor's own beta to the market (``None`` when the factor or market
    series is unavailable, in which case every ``gamma`` is 0)."""

    gamma: dict[str, float]
    factor_beta: float | None


def _weekly_log_returns(series: pd.Series) -> pd.Series:
    r = cast(pd.Series, np.log(series / series.shift(1))).dropna()
    r.index = pd.to_datetime(r.index).to_period("W")
    return r.groupby(level=0).sum()


def estimate_factor_sensitivities(
    tickers: Sequence[str],
    market_series: pd.Series | None,
    factor_series: pd.Series | None,
    proxy_series: Mapping[str, pd.Series | None],
    fallback_series: Mapping[str, pd.Series | None],
    cash_like: Collection[str] = (),
    factor_name: str = "factor",
    diagnostics: Diagnostics | None = None,
) -> FactorSensitivities:
    """Sensitivity of each ticker to a sector factor purged of the market
    (legacy ``_st_stima_fattore``): ``r_t = a + b*r_mkt + g*e_f`` with
    ``e_f = r_factor - bf*r_mkt``, weekly log returns over 5 years; ``g`` is
    rounded to three decimals.

    Cash-like tickers get 0. A ticker with no series or fewer than 52
    overlapping weeks gets 0 and a ``stress_factor_fallback`` diagnostic. If
    the market or factor series is missing, every sensitivity is 0,
    ``factor_beta`` is ``None`` and ``stress_factor_unavailable`` is recorded.
    """
    diag = Diagnostics() if diagnostics is None else diagnostics
    if market_series is None or factor_series is None:
        diag.warn(
            "stress_factor_unavailable",
            f"{factor_name}/market series unavailable: sector shock not applied.",
            factor=factor_name,
        )
        return FactorSensitivities(dict.fromkeys(tickers, 0.0), None)

    base = pd.concat(
        [_weekly_log_returns(factor_series), _weekly_log_returns(market_series)],
        axis=1,
        keys=["f", "m"],
    ).dropna()
    f_arr = base["f"].to_numpy(dtype=float)
    m_arr = base["m"].to_numpy(dtype=float)
    cov_matrix = np.cov(f_arr, m_arr)
    bf = float(cov_matrix[0, 1] / cov_matrix[1, 1])
    base["e"] = f_arr - bf * m_arr

    gamma: dict[str, float] = {}
    for t in tickers:
        if t in cash_like:
            gamma[t] = 0.0
            continue
        s = proxy_series.get(t)
        if s is None or len(s) < _MIN_WEEKS:
            s = fallback_series.get(t)
        if s is None:
            gamma[t] = 0.0
            diag.warn(
                "stress_factor_fallback",
                f"{t}: no series, {factor_name} sensitivity set to 0.",
                ticker=t,
            )
            continue
        d = pd.concat([_weekly_log_returns(s).rename("r"), base[["m", "e"]]], axis=1).dropna()
        if len(d) < _MIN_WEEKS:
            gamma[t] = 0.0
            diag.warn(
                "stress_factor_fallback",
                f"{t}: short history, {factor_name} sensitivity set to 0.",
                ticker=t,
            )
            continue
        x = np.column_stack([np.ones(len(d)), d["m"], d["e"]])
        coef = np.linalg.lstsq(x, d["r"].to_numpy(), rcond=None)[0]
        gamma[t] = round(float(coef[2]), 3)
    return FactorSensitivities(gamma, bf)


def price_change_for_shock(duration: float, shock_bps: float) -> float:
    """Linear price change for a parallel rate shock of ``shock_bps`` basis
    points, convexity ignored (legacy ``_st_perdita_bond``).

    Duplicated from ``fixed_income.duration.price_change_for_shock`` on
    purpose; see the module docstring.
    """
    return -duration * (shock_bps / 10000.0)


@dataclass(frozen=True)
class StressResult:
    """One row of the historical or parametric stress table (legacy
    ``_st_esegui_storici``/``_st_esegui_parametrici`` result dict)."""

    name: str
    kind: Literal["historical", "parametric"]
    loss_amount: float
    loss_pct: float
    value_after: float
    detail: dict[str, tuple[float, str]]
    proxies_used: list[str]


def run_historical(
    scenarios: Sequence[HistoricalScenario],
    replay: Mapping[str, Mapping[str, tuple[float | None, str]]],
    values: Mapping[str, float],
    bond_values: Mapping[str, float],
    bond_durations: Mapping[str, float],
    bond_names: Mapping[str, str],
    total_value: float,
) -> list[StressResult]:
    """Apply the real historical changes selected by :func:`historical_replay`
    to the portfolio (legacy ``_st_esegui_storici``)."""
    results: list[StressResult] = []
    for scenario in scenarios:
        loss = 0.0
        detail: dict[str, tuple[float, str]] = {}
        proxies_used: list[str] = []
        for t, v in values.items():
            change, source = replay[scenario.name][t]
            if change is None:
                detail[t] = (0.0, "n/a")
                continue
            loss += v * change
            detail[t] = (change, source)
            if source.startswith("proxy"):
                proxies_used.append(t)
        for isin, v in bond_values.items():
            shock = price_change_for_shock(bond_durations[isin], scenario.rate_shock_bps)
            loss += v * shock
            detail[bond_names[isin]] = (shock, "duration")
        results.append(
            StressResult(
                name=scenario.name,
                kind="historical",
                loss_amount=loss,
                loss_pct=loss / total_value,
                value_after=total_value + loss,
                detail=detail,
                proxies_used=proxies_used,
            )
        )
    return results


def run_parametric(
    scenarios: Sequence[ParametricScenario],
    betas: Mapping[str, float],
    values: Mapping[str, float],
    bond_values: Mapping[str, float],
    bond_durations: Mapping[str, float],
    bond_names: Mapping[str, str],
    total_value: float,
    factor_sensitivities: Mapping[str, FactorSensitivities] | None = None,
) -> list[StressResult]:
    """Apply beta-scaled market shocks, the estimated sector-factor shock and
    per-instrument extra shocks to the portfolio (legacy
    ``_st_esegui_parametrici``).

    ``factor_sensitivities[scenario.name]`` comes from
    :func:`estimate_factor_sensitivities` for the scenario's factor; the part
    of the factor shock not explained by the market is
    ``factor.shock - bf * market_shock`` and each ticker takes ``gamma`` times
    that. A scenario whose factor could not be estimated (``factor_beta`` is
    ``None``) is market-only. Parametric scenarios never report proxies.
    """
    sens = factor_sensitivities or {}
    results: list[StressResult] = []
    for scenario in scenarios:
        loss = 0.0
        detail: dict[str, tuple[float, str]] = {}
        gamma: Mapping[str, float] = {}
        factor_extra = 0.0
        found = sens.get(scenario.name)
        if scenario.factor is not None and found is not None and found.factor_beta is not None:
            gamma = found.gamma
            factor_extra = scenario.factor.shock - found.factor_beta * scenario.market_shock
        for t, v in values.items():
            shock = (
                betas[t] * scenario.market_shock
                + gamma.get(t, 0.0) * factor_extra
                + scenario.extra.get(t, 0.0)
            )
            loss += v * shock
            detail[t] = (shock, "beta")
        for isin, v in bond_values.items():
            shock = price_change_for_shock(bond_durations[isin], scenario.rate_shock_bps)
            loss += v * shock
            detail[bond_names[isin]] = (shock, "duration")
        results.append(
            StressResult(
                name=scenario.name,
                kind="parametric",
                loss_amount=loss,
                loss_pct=loss / total_value,
                value_after=total_value + loss,
                detail=detail,
                proxies_used=[],
            )
        )
    return results
