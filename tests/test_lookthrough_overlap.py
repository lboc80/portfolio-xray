"""Fund overlap: pairs, summary and Venn geometry against the reference run,
plus properties of the circle-intersection geometry."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from portfolio_xray.config import AppConfig
from portfolio_xray.lookthrough.aggregate import FundInput, build_lookthrough
from portfolio_xray.lookthrough.overlap import (
    centre_distance,
    lens_area,
    overlap_summary,
    pairwise_overlap,
    values_per_fund,
    venn_geometry,
)
from portfolio_xray.testing.scenario import ReferenceScenario, reference_scenario
from tests.test_lookthrough_aggregate import frame_of
from tests.test_lookthrough_fetch import EQUITY_ETFS, lookup
from tests.test_lookthrough_normalize import fixed_key


@pytest.fixture(scope="module")
def rows(
    example_config: AppConfig,
    reference: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> pd.DataFrame:
    scenario: ReferenceScenario = reference_scenario()
    values = reference["portfolio"]["etf_values"]
    directory = tmp_path_factory.mktemp("holdings")
    funds = [
        FundInput(t, values[t], lookup(example_config, t, scenario.http, directory))
        for t in EQUITY_ETFS
    ]
    return build_lookthrough(funds)[0]


def test_pairs_match_the_reference(rows: pd.DataFrame, reference: dict[str, Any]) -> None:
    ref = frame_of(reference["lookthrough"]["overlap_pairs"])
    pairs, _ = pairwise_overlap(rows)
    assert pairs["fund_a"].tolist() == ref["A"].tolist()
    assert pairs["fund_b"].tolist() == ref["B"].tolist()
    assert pairs["n_common"].tolist() == ref["n_comuni"].tolist()
    for ours, theirs in {
        "value_a": "val_a",
        "value_b": "val_b",
        "shared_eur": "eur",
        "share_a": "q_a",
        "share_b": "q_b",
        "share_min": "q_min",
        "name_share_a": "nome_a",
        "name_share_b": "nome_b",
    }.items():
        assert pairs[ours].to_numpy() == pytest.approx(ref[theirs].to_numpy(), rel=1e-9), ours


def test_values_per_fund_match_the_reference(rows: pd.DataFrame, reference: dict[str, Any]) -> None:
    ref = reference["lookthrough"]["overlap_values_per_fund"]
    got = values_per_fund(rows)
    assert sorted(got) == sorted(ref)
    for fund, payload in ref.items():
        assert got[fund].index.tolist() == [fixed_key(k) for k in payload["index"]]
        assert got[fund].to_numpy() == pytest.approx(payload["values"], rel=1e-9)


def test_summary_matches_the_reference(rows: pd.DataFrame, reference: dict[str, Any]) -> None:
    ref = reference["lookthrough"]["overlap_summary"]
    s = overlap_summary(rows)
    assert s is not None
    assert (s.n_companies, s.n_multi) == (ref["n_aziende"], ref["n_multi"])
    assert s.multi_share == pytest.approx(ref["quota_multi"])
    assert s.multi_eur == pytest.approx(ref["eur_multi"])
    assert s.double_eur == pytest.approx(ref["eur_doppi"])
    assert s.base == pytest.approx(ref["base"])


def test_venn_geometry_matches_the_reference(rows: pd.DataFrame, reference: dict[str, Any]) -> None:
    pairs, _ = pairwise_overlap(rows)
    geo = venn_geometry(pairs)
    ref = reference["lookthrough"]["venn_geometry"]
    assert geo["fund_a"].tolist() == [r["A"] for r in ref]
    assert geo["radius_a"].to_numpy() == pytest.approx([r["r_a"] for r in ref], rel=1e-9)
    assert geo["radius_b"].to_numpy() == pytest.approx([r["r_b"] for r in ref], rel=1e-9)
    assert geo["distance"].to_numpy() == pytest.approx([r["distance"] for r in ref], rel=1e-9)


def test_residual_rows_are_not_companies() -> None:
    rows = pd.DataFrame(
        {
            "fund": ["A", "A", "B", "B"],
            "key": ["X", "__rest", "X", "__rest"],
            "value_eur": [60.0, 40.0, 30.0, 70.0],
            "residual": [False, True, False, True],
        }
    )
    pairs, per_fund = pairwise_overlap(rows)
    assert per_fund["A"].sum() == 60.0
    assert pairs["shared_eur"].tolist() == [30.0]
    assert pairs["share_min"].tolist() == [1.0]
    s = overlap_summary(rows)
    assert s is not None and (s.n_multi, s.multi_eur, s.double_eur) == (1, 90.0, 30.0)


def test_empty_inputs() -> None:
    empty = pd.DataFrame(columns=["fund", "key", "value_eur", "residual"]).astype(
        {"residual": bool}
    )
    pairs, per_fund = pairwise_overlap(empty)
    assert pairs.empty and per_fund == {}
    assert overlap_summary(empty) is None
    assert venn_geometry(pairs).empty


def test_lens_area_limits() -> None:
    assert lens_area(10.0, 3.0, 4.0) == 0.0  # disjoint
    assert lens_area(7.0, 3.0, 4.0) == 0.0  # tangent
    assert lens_area(1.0, 3.0, 4.0) == pytest.approx(math.pi * 9)  # one inside the other
    assert lens_area(0.0, 2.0, 2.0) == pytest.approx(math.pi * 4)  # coincident


def test_centre_distance_limits() -> None:
    assert centre_distance(3.0, 4.0, 0.0) == pytest.approx(7.0)  # no overlap: tangent
    assert centre_distance(3.0, 4.0, math.pi * 9) == pytest.approx(1.0)  # full containment


def test_lens_area_inverts_centre_distance() -> None:
    rng = np.random.default_rng(7)
    for _ in range(200):
        r1, r2 = rng.uniform(0.5, 50.0, size=2)
        area = rng.uniform(0.01, 0.99) * math.pi * min(r1, r2) ** 2
        d = centre_distance(r1, r2, area)
        assert abs(r1 - r2) <= d <= r1 + r2
        assert lens_area(d, r1, r2) == pytest.approx(area, rel=1e-9)


def _rows(*holdings: tuple[str, str, float, bool]) -> pd.DataFrame:
    return pd.DataFrame(holdings, columns=["fund", "key", "value_eur", "residual"])


def _pair(rows: pd.DataFrame) -> pd.Series:
    return pairwise_overlap(rows)[0].iloc[0]


@pytest.mark.parametrize("scale", [1.0, 0.1, 25.0])
def test_the_overlap_of_the_weights_ignores_the_amounts(scale: float) -> None:
    pair = _pair(
        _rows(
            ("BIG", "X", 800.0, False),
            ("BIG", "Y", 200.0, False),
            ("SMALL", "X", 20.0 * scale, False),
            ("SMALL", "Y", 80.0 * scale, False),
        )
    )
    assert pair["weight_overlap"] == pytest.approx(0.2 + 0.2)


def test_the_same_fund_twice_has_the_same_weights() -> None:
    pair = _pair(
        _rows(
            ("A", "X", 60.0, False),
            ("A", "Y", 40.0, False),
            ("B", "X", 6.0, False),
            ("B", "Y", 4.0, False),
        )
    )
    assert pair["weight_overlap"] == pytest.approx(1.0)


def test_partial_data_is_not_extrapolated() -> None:
    pair = _pair(
        _rows(
            ("A", "X", 100.0, False),
            ("B", "X", 50.0, False),
            ("B", "__other", 50.0, True),
        )
    )
    assert pair["weight_overlap"] == pytest.approx(0.5)
