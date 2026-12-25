"""From per-fund holdings to the portfolio look-through: one row per
(fund, holding), then aggregates by company, country and sector, the coverage
of the data and the concentration metrics.

Everything here is pure: the holdings are fetched elsewhere
(:mod:`portfolio_xray.lookthrough.fetch`) and passed in. Shares of a fund
whose data is missing are never redistributed over the other holdings: they
show up as an explicit "data not available" row.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_xray.lookthrough.fetch import FundHoldings
from portfolio_xray.lookthrough.normalize import UNKNOWN, company_key, reclassify_internal_funds

__all__ = [
    "COMPANY_COLUMNS",
    "COVERAGE_COLUMNS",
    "ROW_COLUMNS",
    "Concentration",
    "CoverageSummary",
    "FundInput",
    "build_lookthrough",
    "by_company",
    "by_country",
    "by_sector",
    "concentration_metrics",
    "coverage_summary",
    "match_group",
    "to_export_frame",
]

ROW_COLUMNS = (
    "name",
    "isin",
    "country",
    "sector",
    "weight",
    "residual",
    "fund",
    "value_eur",
    "key",
)
COVERAGE_COLUMNS = ("fund", "value", "source", "as_of", "count", "covered", "note", "origin")
COMPANY_COLUMNS = ("company", "country", "sector", "value", "funds")

_CLASS_SUFFIX = re.compile(r"(?i)[\s,]+(class|cl\.?|series)\s+[a-z]\.?$")
_ISIN = r"[A-Z]{2}[A-Z0-9]{9}[0-9]"


@dataclass(frozen=True)
class FundInput:
    """One equity fund of the portfolio and what it holds."""

    ticker: str
    value: float
    """Current value of the position in EUR."""
    holdings: FundHoldings


def _bare(ticker: str) -> str:
    return ticker.split(".")[0]


def build_lookthrough(funds: Sequence[FundInput]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows per (fund, holding) and the coverage table, funds by decreasing value.

    ``rows`` has the columns :data:`ROW_COLUMNS`: the holding's ``weight`` is
    its percent of the fund, ``value_eur`` that share of the position, ``key``
    the company key (itemised rows) or ``__<name>`` (residual rows). A fund
    without data contributes a single residual "data not available" row with
    country and sector ``n/a``. ``coverage`` has one row per fund
    (:data:`COVERAGE_COLUMNS`); ``covered`` is the fraction of the fund
    itemised after internal funds are set aside.
    """
    parts: list[pd.DataFrame] = []
    coverage: list[dict[str, object]] = []
    for fund in sorted(funds, key=lambda f: -f.value):
        held = fund.holdings
        if held.frame is None or held.frame.empty:
            coverage.append(
                {
                    "fund": fund.ticker,
                    "value": fund.value,
                    "source": held.source,
                    "as_of": "-",
                    "count": 0,
                    "covered": 0.0,
                    "note": held.note,
                    "origin": held.origin,
                }
            )
            parts.append(
                pd.DataFrame(
                    [
                        {
                            "name": f"(data not available - {_bare(fund.ticker)})",
                            "isin": "",
                            "country": UNKNOWN,
                            "sector": UNKNOWN,
                            "weight": 100.0,
                            "residual": True,
                            "fund": fund.ticker,
                            "value_eur": fund.value,
                        }
                    ]
                )
            )
            continue
        frame = reclassify_internal_funds(held.frame.copy())
        frame["residual"] = frame["residual"].eq(True)
        itemised = float(frame.loc[~frame["residual"], "weight"].sum())
        frame["fund"] = fund.ticker
        frame["value_eur"] = frame["weight"] / 100.0 * fund.value
        parts.append(frame)
        coverage.append(
            {
                "fund": fund.ticker,
                "value": fund.value,
                "source": held.source,
                "as_of": held.as_of or "-",
                "count": int((~frame["residual"]).sum()),
                "covered": itemised / 100.0,
                "note": held.note,
                "origin": held.origin,
            }
        )
    if not parts:
        return (
            pd.DataFrame(columns=list(ROW_COLUMNS)),
            pd.DataFrame(columns=list(COVERAGE_COLUMNS)),
        )
    rows = pd.concat(parts, ignore_index=True)
    rows["key"] = [
        f"__{name}" if residual else company_key(name)
        for name, residual in zip(rows["name"], rows["residual"], strict=True)
    ]
    rows["key"] = _same_isin_same_key(rows)
    return rows[list(ROW_COLUMNS)], pd.DataFrame(coverage, columns=list(COVERAGE_COLUMNS))


def _same_isin_same_key(rows: pd.DataFrame) -> pd.Series:
    """The company keys, with those that share an ISIN made one.

    Sources spell the same company differently ("GSK", "GlaxoSmithKline"): the
    ISIN says it is the same. Names still join what ISINs cannot, such as two
    share classes or a file with no ISINs. Of the joined keys the shortest is
    kept (the first in alphabetical order on a tie).
    """
    valid = ~rows["residual"] & rows["isin"].astype(str).str.fullmatch(_ISIN)
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        while parent.get(key, key) != key:
            key = parent[key]
        return key

    for _, keys in rows[valid].groupby("isin")["key"]:
        roots = sorted({root(k) for k in keys.unique()}, key=lambda k: (len(k), k))
        for other in roots[1:]:
            parent[other] = roots[0]
    return rows["key"].map(root)


# ------------------------------------------------------------------- coverage
@dataclass(frozen=True)
class CoverageSummary:
    """How much of the equity sleeve the data itemises."""

    equity_value: float
    """Value of the funds in the look-through (EUR)."""
    covered_value: float
    """Part of it that is itemised per holding (EUR)."""
    approximate: bool
    """Any fund not covered by a manual file, or less than fully covered."""
    proxy_funds: tuple[str, ...]
    """Funds read from a substitute on a different index (note ``proxy``)."""

    @property
    def fraction(self) -> float:
        return self.covered_value / self.equity_value if self.equity_value else 0.0


def coverage_summary(coverage: pd.DataFrame) -> CoverageSummary:
    """Summarise :func:`build_lookthrough`'s coverage table."""
    equity = float(coverage["value"].sum())
    covered = float((coverage["value"] * coverage["covered"]).sum())
    approximate = bool((coverage["note"] != "manual").any() or covered < equity - 0.01)
    proxies = coverage.loc[coverage["note"].str.contains("proxy", na=False), "fund"]
    return CoverageSummary(equity, covered, approximate, tuple(_bare(t) for t in proxies))


# ----------------------------------------------------------------- aggregates
def _company_names(keys: pd.Series, names: pd.Series) -> pd.Series:
    """Per key, the most frequent spelling without share class; on a tie the
    shortest, then the one met first. An all-capitals name is title-cased."""
    cleaned = names.astype(str).str.replace(_CLASS_SUFFIX, "", regex=True).str.strip()
    pairs = pd.DataFrame({"key": keys.to_numpy(), "name": cleaned.to_numpy()})
    pairs["order"] = range(len(pairs))
    spellings = pairs.groupby(["key", "name"], sort=False).agg(
        count=("order", "size"), first=("order", "min")
    )
    spellings = spellings.reset_index()
    spellings["length"] = spellings["name"].str.len()
    best = spellings.sort_values(
        ["key", "count", "length", "first"], ascending=[True, False, True, True]
    ).drop_duplicates("key")
    chosen = best.set_index("key")["name"]
    return chosen.where(~chosen.str.isupper(), chosen.str.title())


def _modes(keys: pd.Series, values: pd.Series) -> pd.Series:
    """Per key, the most frequent known value (the first in sort order on a
    tie), or :data:`UNKNOWN` when there is none."""
    pairs = pd.DataFrame({"key": keys.to_numpy(), "value": values.astype(str).to_numpy()})
    pairs = pairs[(pairs["value"] != "") & (pairs["value"] != UNKNOWN)]
    counts = pairs.groupby(["key", "value"]).size().rename("count").reset_index()
    best = counts.sort_values(
        ["key", "count", "value"], ascending=[True, False, True]
    ).drop_duplicates("key")
    return best.set_index("key")["value"]


def by_company(rows: pd.DataFrame) -> pd.DataFrame:
    """Itemised holdings grouped by company key, largest first.

    Columns :data:`COMPANY_COLUMNS`: display name, most frequent country and
    sector, total value (EUR) and the funds that hold it (bare tickers,
    sorted, comma-separated).

    Every column is computed over the whole frame at once: a per-company
    Python function would be called thousands of times.
    """
    detail = rows[~rows["residual"]]
    if detail.empty:
        return pd.DataFrame(columns=list(COMPANY_COLUMNS))
    keys = detail["key"]
    value = detail.groupby("key")["value_eur"].sum()
    held = pd.DataFrame(
        {"key": keys.to_numpy(), "fund": detail["fund"].astype(str).map(_bare).to_numpy()}
    ).drop_duplicates()
    funds = held.sort_values(["key", "fund"]).groupby("key")["fund"].agg(", ".join)
    grouped = pd.DataFrame(
        {
            "company": _company_names(keys, detail["name"]),
            "country": _modes(keys, detail["country"]),
            "sector": _modes(keys, detail["sector"]),
            "value": value,
            "funds": funds,
        },
        index=value.index,
    )
    grouped[["country", "sector"]] = grouped[["country", "sector"]].fillna(UNKNOWN)
    out = grouped.reset_index(drop=True)
    return out.sort_values("value", ascending=False, kind="stable").reset_index(drop=True)


def by_country(rows: pd.DataFrame) -> pd.Series:
    """Value (EUR) per country, residual rows included, largest first."""
    return rows.groupby("country")["value_eur"].sum().sort_values(ascending=False, kind="stable")


def by_sector(rows: pd.DataFrame) -> pd.Series:
    """Value (EUR) per sector, residual rows included, largest first."""
    sectors = rows["sector"].replace({"": UNKNOWN})
    return rows.groupby(sectors)["value_eur"].sum().sort_values(ascending=False, kind="stable")


def match_group(name: object, patterns: Sequence[str]) -> bool:
    """Whether ``name`` (upper-cased, trimmed) matches any pattern *in full*.

    The match is anchored on purpose: a substring test counts "SUMITOMO METAL
    MINING" as META and "APPLE HOSPITALITY REIT" as APPLE.
    """
    text = str(name).upper().strip()
    return any(re.fullmatch(p, text) for p in patterns)


# -------------------------------------------------------------- concentration
@dataclass(frozen=True)
class Concentration:
    """Concentration of the portfolio, between funds and between companies."""

    hhi_funds: float
    effective_funds: float
    hhi_companies: float
    effective_companies: float
    n_companies: int
    top_shares: dict[int, float]
    """Share of the *portfolio* held in the largest ``n`` companies, for
    ``n`` in 10, 50, 100."""
    highlight_portfolio: float
    """Share of the portfolio in the highlight group's companies."""
    highlight_equity: float
    """The same as a share of the look-through equity."""
    highlight_benchmark: float | None
    """The group's share inside the benchmark fund's own holdings; ``None``
    when the benchmark is not in the look-through or has no itemised data."""
    country_shares: pd.Series
    """Share of the look-through equity per country, largest first."""


def concentration_metrics(
    fund_values: dict[str, float],
    rows: pd.DataFrame,
    companies: pd.DataFrame,
    total_value: float,
    *,
    highlight_patterns: Sequence[str],
    benchmark: str | None = None,
) -> Concentration:
    """The concentration numbers of the look-through.

    ``fund_values`` are all the ETF positions (cash-like included, as in the
    legacy), ``total_value`` the portfolio's declared total (the denominator
    of the "share of the portfolio"). An empty ``companies`` table gives NaN
    company metrics.
    """
    weights = np.array(list(fund_values.values()), dtype=float)
    weights = weights / weights.sum()
    hhi_funds = float(np.sum(weights**2))

    equity = float(rows["value_eur"].sum())
    if companies.empty:
        hhi_companies, n_companies = float("nan"), 0
        top = dict.fromkeys((10, 50, 100), 0.0)
        highlight_p = highlight_e = 0.0
    else:
        shares = companies["value"] / companies["value"].sum()
        hhi_companies = float(np.sum(shares**2))
        n_companies = len(companies)
        top = {n: float(companies["value"].head(n).sum() / total_value) for n in (10, 50, 100)}
        is_group = companies["company"].map(lambda n: match_group(n, highlight_patterns))
        group_value = float(companies.loc[is_group, "value"].sum())
        highlight_p, highlight_e = group_value / total_value, group_value / equity

    bench_share = None
    if benchmark is not None:
        of_fund = rows[rows["fund"] == benchmark]
        detail = of_fund[~of_fund["residual"]]
        if len(detail):
            is_group = detail["name"].map(lambda n: match_group(n, highlight_patterns))
            bench_share = float(
                detail.loc[is_group, "value_eur"].sum() / of_fund["value_eur"].sum()
            )

    return Concentration(
        hhi_funds=hhi_funds,
        effective_funds=1.0 / hhi_funds,
        hhi_companies=hhi_companies,
        effective_companies=1.0 / hhi_companies if hhi_companies > 0 else float("nan"),
        n_companies=n_companies,
        top_shares=top,
        highlight_portfolio=highlight_p,
        highlight_equity=highlight_e,
        highlight_benchmark=bench_share,
        country_shares=by_country(rows) / equity if equity else pd.Series(dtype=float),
    )


# --------------------------------------------------------------------- export
def to_export_frame(
    companies: pd.DataFrame, rows: pd.DataFrame, total_value: float
) -> pd.DataFrame:
    """The look-through as a flat table for a CSV: the companies, then one
    row per residual (``<name> [<fund>]``) with its value and portfolio
    weight."""
    equity = float(rows["value_eur"].sum())
    out = companies.rename(columns=str.title).copy()
    out["Value_EUR_portfolio"] = out.pop("Value").round(2)
    out["Weight_pct_portfolio"] = (out["Value_EUR_portfolio"] / total_value * 100).round(4)
    out["Weight_pct_equity"] = (out["Value_EUR_portfolio"] / equity * 100).round(4)
    residual = rows[rows["residual"]]
    if len(residual):
        extra = pd.DataFrame(
            {
                "Company": residual["name"] + " [" + residual["fund"].map(_bare) + "]",
                "Country": residual["country"],
                "Sector": residual["sector"],
                "Funds": residual["fund"].map(_bare),
                "Value_EUR_portfolio": residual["value_eur"].round(2),
                "Weight_pct_portfolio": (residual["value_eur"] / total_value * 100).round(4),
            }
        )
        out = pd.concat([out, extra], ignore_index=True)
    return out
