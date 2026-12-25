"""Overlap between funds: how much of two funds is the same thing.

For every company held by both funds the common part is the smaller of the two
amounts invested; summed over all companies it is the amount that two funds
share, and also the intersection area of their circles in the Venn diagram.
Only the itemised part of each fund counts (residual rows are not companies).

That amount depends on how much is invested in each fund: a small fund next to a
big one on the same market looks contained in it whatever its weights are. The
``weight_overlap`` does not: it is the sum, company by company, of the smaller
of the two *weights inside the funds* (1 = the same fund, 0 = nothing in common).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PAIR_COLUMNS = (
    "fund_a",
    "fund_b",
    "value_a",
    "value_b",
    "shared_eur",
    "share_a",
    "share_b",
    "share_min",
    "weight_overlap",
    "n_common",
    "name_share_a",
    "name_share_b",
)


def values_per_fund(rows: pd.DataFrame) -> dict[str, pd.Series]:
    """``{fund: Series(company key -> EUR)}`` over the itemised rows only."""
    detail = rows[~rows["residual"]]
    if detail.empty:
        return {}
    per = detail.groupby(["fund", "key"])["value_eur"].sum()
    out: dict[str, pd.Series] = {}
    for fund in per.index.get_level_values(0).unique():
        series = per.loc[fund]
        if float(series.sum()) > 0:
            out[str(fund)] = series
    return out


def pairwise_overlap(
    rows: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Every pair of funds with at least one company in common, sorted by the
    shared share of the smaller fund (decreasing). Also returns the per-fund
    values it was computed from."""
    per_fund = values_per_fund(rows)
    # weights are against the whole fund, residual rows included: with partial
    # data the overlap of the weights is a lower bound, not an extrapolation
    whole = rows.groupby("fund")["value_eur"].sum()
    funds = sorted(per_fund, key=lambda f: -float(per_fund[f].sum()))
    records: list[dict[str, object]] = []
    for i, a in enumerate(funds):
        for b in funds[i + 1 :]:
            va, vb = per_fund[a], per_fund[b]
            common = va.index.intersection(vb.index)
            if len(common) == 0:
                continue
            shared = float(np.minimum(va[common].to_numpy(), vb[common].to_numpy()).sum())
            tot_a, tot_b = float(va.sum()), float(vb.sum())
            weights_a = va[common].to_numpy() / float(whole[a])
            weights_b = vb[common].to_numpy() / float(whole[b])
            records.append(
                {
                    "fund_a": a,
                    "fund_b": b,
                    "value_a": tot_a,
                    "value_b": tot_b,
                    "shared_eur": shared,
                    "share_a": shared / tot_a,
                    "share_b": shared / tot_b,
                    "share_min": shared / min(tot_a, tot_b),
                    "weight_overlap": float(np.minimum(weights_a, weights_b).sum()),
                    "n_common": len(common),
                    # "by name" share: weight held in companies the other fund
                    # also holds, regardless of how much they weigh there
                    "name_share_a": float(va[common].sum()) / tot_a,
                    "name_share_b": float(vb[common].sum()) / tot_b,
                }
            )
    pairs = pd.DataFrame.from_records(records, columns=list(PAIR_COLUMNS))
    if len(pairs):
        pairs = pairs.sort_values("share_min", ascending=False, kind="stable").reset_index(
            drop=True
        )
    return pairs, per_fund


@dataclass(frozen=True)
class OverlapSummary:
    n_companies: int
    n_multi: int
    """Companies held through more than one fund."""
    multi_share: float
    multi_eur: float
    double_eur: float
    """Money in those companies beyond the largest single-fund holding."""
    base: float


def overlap_summary(rows: pd.DataFrame) -> OverlapSummary | None:
    """How much of the equity comes from more than one fund (``None`` when
    there is nothing itemised)."""
    detail = rows[~rows["residual"]]
    if detail.empty:
        return None
    per = detail.groupby(["key", "fund"])["value_eur"].sum()
    g = per.groupby("key").agg(val="sum", n="size", mx="max")
    base = float(g["val"].sum())
    if base <= 0:
        return None
    multi = g[g["n"] > 1]
    return OverlapSummary(
        n_companies=len(g),
        n_multi=len(multi),
        multi_share=float(multi["val"].sum()) / base,
        multi_eur=float(multi["val"].sum()),
        double_eur=float((multi["val"] - multi["mx"]).sum()),
        base=base,
    )


def lens_area(distance: float, r1: float, r2: float) -> float:
    """Area of the intersection of two circles whose centres are ``distance`` apart."""
    if distance >= r1 + r2:
        return 0.0
    if distance <= abs(r1 - r2):
        return float(np.pi * min(r1, r2) ** 2)
    d = distance
    a1 = r1**2 * np.arccos(np.clip((d**2 + r1**2 - r2**2) / (2 * d * r1), -1, 1))
    a2 = r2**2 * np.arccos(np.clip((d**2 + r2**2 - r1**2) / (2 * d * r2), -1, 1))
    k = max((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0.0)
    return float(a1 + a2 - 0.5 * np.sqrt(k))


def centre_distance(r1: float, r2: float, area: float) -> float:
    """Distance between centres that gives exactly ``area`` of intersection
    (bisection: the lens area decreases with the distance)."""
    lo, hi = abs(r1 - r2), r1 + r2
    if area >= np.pi * min(r1, r2) ** 2 - 1e-9:
        return float(lo)
    if area <= 0:
        return float(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if lens_area(mid, r1, r2) > area:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def venn_geometry(pairs: pd.DataFrame) -> pd.DataFrame:
    """Circle radii (area = invested EUR) and centre distance (lens area =
    shared EUR) for each pair."""
    records = []
    for a, b, value_a, value_b, shared in zip(
        pairs["fund_a"],
        pairs["fund_b"],
        pairs["value_a"].astype(float),
        pairs["value_b"].astype(float),
        pairs["shared_eur"].astype(float),
        strict=True,
    ):
        ra = float(np.sqrt(value_a / np.pi))
        rb = float(np.sqrt(value_b / np.pi))
        records.append(
            {
                "fund_a": a,
                "fund_b": b,
                "radius_a": ra,
                "radius_b": rb,
                "distance": centre_distance(ra, rb, shared),
            }
        )
    return pd.DataFrame.from_records(
        records, columns=["fund_a", "fund_b", "radius_a", "radius_b", "distance"]
    )
