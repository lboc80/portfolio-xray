"""Holdings sources and the per-fund chain (manual file, cache, sources),
exercised against the issuer fakes; the example config's sources must give,
fund by fund, the rows the reference run produced."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from portfolio_analyzer.config import AppConfig
from portfolio_analyzer.config.models import (
    IsharesSource,
    MixPart,
    MixSource,
    StaticHolding,
    StaticSource,
)
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.lookthrough.fetch import (
    TURNOVER_LIMIT,
    FundHoldings,
    holdings_for_instrument,
    turnover,
)
from portfolio_analyzer.lookthrough.issuers import fetch_source
from portfolio_analyzer.lookthrough.normalize import reclassify_internal_funds
from portfolio_analyzer.testing.fakes import FakeHttp, FakeResponse, activate
from portfolio_analyzer.testing.issuer_fakes import IssuerFakes, render_ishares_csv
from portfolio_analyzer.testing.scenario import ReferenceScenario, reference_scenario
from tests.test_lookthrough_normalize import COUNTRY_IT_TO_EN, SECTOR_IT_TO_EN

NOTE_IT_TO_EN = {"diretto": "direct", "proxy": "proxy", "parziale": "partial", "manuale": "manual"}
LABEL_IT_TO_EN = {
    "Altri paesi": "Other countries",
    "n.d.": "n/a",
    "Stati Uniti": "United States",
}
EQUITY_ETFS = ["EUNL.DE", "SXR8.DE", "IS3N.DE", "XMEU.DE", "IUSN.DE", "IS3Q.DE", "QDVE.DE"]
NOW = datetime(2025, 6, 30, 12, 0)


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def instrument(config: AppConfig, ticker: str) -> tuple[str, Any]:
    for isin, cfg in config.instruments.items():
        if cfg.ticker == ticker:
            return isin, cfg
    raise KeyError(ticker)


def lookup(
    config: AppConfig,
    ticker: str,
    http: FakeHttp,
    directory: Path,
    **kwargs: Any,
) -> FundHoldings:
    isin, cfg = instrument(config, ticker)
    with activate(None, http):
        return holdings_for_instrument(
            ticker,
            isin,
            cfg.holdings_sources,
            holdings_dir=directory,
            cache_days=30,
            now=lambda: NOW,
            **kwargs,
        )


def translated(value: str, mapping: dict[str, str]) -> str:
    return mapping.get(value, value)


# ------------------------------------------------------------------ regression
@pytest.mark.parametrize("ticker", EQUITY_ETFS)
def test_example_sources_reproduce_the_reference_rows(
    ticker: str,
    scenario: ReferenceScenario,
    example_config: AppConfig,
    reference: dict[str, Any],
    tmp_path: Path,
) -> None:
    got = lookup(example_config, ticker, scenario.http, tmp_path)
    assert got.frame is not None
    frame = reclassify_internal_funds(got.frame)

    payload = reference["lookthrough"]["rows"]
    ref = pd.DataFrame(payload["data"], columns=payload["columns"])
    ref = ref[ref["ETF"] == ticker].reset_index(drop=True)
    assert len(frame) == len(ref)
    assert frame["weight"].to_numpy() == pytest.approx(ref["peso"].to_numpy(), rel=1e-9)
    assert frame["residual"].tolist() == ref["residuo"].tolist()
    assert frame["isin"].tolist() == ref["isin"].tolist()

    names = []
    for name in ref["nome"]:
        name = name.replace("(ETF interno:", "(internal ETF:")
        name = name.replace("(altri titoli non dettagliati - ", "(other holdings not itemised - ")
        for it, en in {**COUNTRY_IT_TO_EN, **LABEL_IT_TO_EN}.items():
            name = name.replace(f"- {it})", f"- {en})")
        names.append(name)
    assert frame["name"].tolist() == names
    assert frame["country"].tolist() == [
        translated(c, {**COUNTRY_IT_TO_EN, **LABEL_IT_TO_EN}) for c in ref["paese"]
    ]
    assert frame["sector"].tolist() == [
        translated(s, {**SECTOR_IT_TO_EN, **LABEL_IT_TO_EN}) for s in ref["settore"]
    ]


@pytest.mark.parametrize("ticker", EQUITY_ETFS)
def test_example_sources_reproduce_the_reference_coverage(
    ticker: str,
    scenario: ReferenceScenario,
    example_config: AppConfig,
    reference: dict[str, Any],
    tmp_path: Path,
) -> None:
    got = lookup(example_config, ticker, scenario.http, tmp_path)
    payload = reference["lookthrough"]["coverage"]
    ref = pd.DataFrame(payload["data"], columns=payload["columns"]).set_index("ETF").loc[ticker]
    assert got.source == ref["fonte"].replace(" (cache)", "").replace(
        "illustrativo", "illustrative"
    )
    assert got.note == NOTE_IT_TO_EN[str(ref["nota"])]
    assert got.origin in ("download", "static")
    if ticker != "XMEU.DE":  # the Xtrackers file has no date: the reference used the cache's
        assert got.as_of == ref["data"]
    assert got.frame is not None
    assert int((~reclassify_internal_funds(got.frame)["residual"]).sum()) == ref["n"]


# --------------------------------------------------------------------- chain
def test_a_failing_source_falls_through_to_the_next(
    example_config: AppConfig, tmp_path: Path
) -> None:
    http = FakeHttp()
    IssuerFakes(ishares_html={"251882"}).register(http)
    got = lookup(example_config, "EUNL.DE", http, tmp_path)
    assert got.origin == "download"
    assert got.source == "SPDR MSCI World (SPPW)" and got.note == "proxy"


def test_all_sources_failing_is_reported_not_raised(
    example_config: AppConfig, tmp_path: Path
) -> None:
    http = FakeHttp()
    IssuerFakes(ishares_down={"251882"}, ssga_down={"spyw-gy"}).register(http)
    diagnostics = Diagnostics()
    got = lookup(example_config, "EUNL.DE", http, tmp_path, diagnostics=diagnostics)
    assert got.frame is None and got.origin == "failed"
    assert diagnostics.codes() == ["holdings_source_failed", "holdings_source_failed"]


def test_an_instrument_without_sources_is_not_available(tmp_path: Path) -> None:
    diagnostics = Diagnostics()
    got = holdings_for_instrument(
        "ZZZZ.DE", "IE000000000", [], holdings_dir=tmp_path, cache_days=30, diagnostics=diagnostics
    )
    assert got.frame is None and got.origin == "missing" and got.note == "N/D"
    assert diagnostics.has("holdings_unavailable")


def test_xtrackers_tries_the_next_locale(example_config: AppConfig, tmp_path: Path) -> None:
    http = FakeHttp()
    IssuerFakes(dws_failing_locales={"ITA/ITA", "GBR/ENG"}).register(http)
    got = lookup(example_config, "XMEU.DE", http, tmp_path)
    assert got.origin == "download" and got.frame is not None
    assert [u.split("/export/")[1][:7] for u, _ in http.calls] == ["ITA/ITA", "GBR/ENG", "DEU/DEU"]
    assert got.as_of is None


# --------------------------------------------------------------------- cache
def test_a_fresh_cache_is_used_and_an_old_one_is_not(
    example_config: AppConfig, tmp_path: Path
) -> None:
    http = FakeHttp()
    IssuerFakes().register(http)
    first = lookup(example_config, "SXR8.DE", http, tmp_path)
    calls = len(http.calls)
    assert first.origin == "download" and calls == 1

    again = lookup(example_config, "SXR8.DE", http, tmp_path)
    assert len(http.calls) == calls
    assert again.origin == "cache" and again.source == "iShares Core S&P 500 (cache)"
    assert again.as_of == first.as_of
    pd.testing.assert_frame_equal(again.frame, first.frame)  # type: ignore[arg-type]

    isin, cfg = instrument(example_config, "SXR8.DE")
    with activate(None, http):
        later = holdings_for_instrument(
            "SXR8.DE",
            isin,
            cfg.holdings_sources,
            holdings_dir=tmp_path,
            cache_days=30,
            now=lambda: NOW + timedelta(days=31),
        )
    assert later.origin == "download" and len(http.calls) == calls + 1


def test_a_cache_made_for_another_configuration_is_ignored(
    example_config: AppConfig, tmp_path: Path
) -> None:
    http = FakeHttp()
    IssuerFakes().register(http)
    lookup(example_config, "SXR8.DE", http, tmp_path)
    isin, _ = instrument(example_config, "SXR8.DE")
    other = [IsharesSource(product_id=251882, slug="x", name="World")]  # another fund, same slot
    with activate(None, http):
        got = holdings_for_instrument(
            "SXR8.DE", isin, other, holdings_dir=tmp_path, cache_days=30, now=lambda: NOW
        )
    assert got.origin == "download" and got.source == "World"


def test_a_download_that_is_another_fund_is_rejected(tmp_path: Path) -> None:
    source = IsharesSource(product_id=1, slug="x", name="Fund")
    body = {"fund": "world"}

    def get(url: str, timeout: float = 40, extra_headers: Any = None) -> FakeResponse:
        del url, timeout, extra_headers
        return FakeResponse(content=render_ishares_csv(body["fund"]))

    holdings_dir = tmp_path
    clock = {"now": NOW}
    kwargs: dict[str, Any] = {
        "holdings_dir": holdings_dir,
        "cache_days": 30,
        "get": get,
        "now": lambda: clock["now"],
    }
    first = holdings_for_instrument("A.DE", "IE0000000001", [source], **kwargs)
    assert first.origin == "download"

    clock["now"] = NOW + timedelta(days=40)  # the cache has expired
    body["fund"] = "em"  # the "same" fund now returns entirely different names
    diagnostics = Diagnostics()
    second = holdings_for_instrument(
        "A.DE", "IE0000000001", [source], diagnostics=diagnostics, **kwargs
    )
    assert second.frame is None and second.origin == "failed"
    assert diagnostics.has("holdings_source_failed")
    assert "wrong fund" in diagnostics[0].message


def test_turnover() -> None:
    def frame(weights: dict[str, float]) -> pd.DataFrame:
        return pd.DataFrame(
            {"name": list(weights), "weight": list(weights.values()), "residual": False}
        )

    a = frame({"APPLE INC": 60.0, "MICROSOFT CORP": 40.0})
    assert turnover(a, a) == 0.0
    assert turnover(a, frame({"NVIDIA CORP": 100.0})) == pytest.approx(1.0)
    assert turnover(a, frame({"APPLE INC": 50.0, "MICROSOFT CORP": 40.0, "SAP SE": 10.0})) == (
        pytest.approx(0.1)
    )
    assert 0 < TURNOVER_LIMIT < 1


# ------------------------------------------------------------------- manual
MANUAL_CSV = (
    "Name,ISIN,Country,Sector,Weight (%)\n"
    "Alpha Corp,US0000000001,United States,Financials,60\n"
    "Beta SA,FR0000000002,France,Industrials,40\n"
)


def never(*_: Any, **__: Any) -> Any:  # pragma: no cover - must not be called
    raise AssertionError("the network must not be touched")


def test_a_manual_file_wins_over_every_source(example_config: AppConfig, tmp_path: Path) -> None:
    isin, cfg = instrument(example_config, "SXR8.DE")
    (tmp_path / f"{isin.lower()}.csv").write_text(MANUAL_CSV, encoding="utf-8")
    got = holdings_for_instrument(
        "SXR8.DE", isin, cfg.holdings_sources, holdings_dir=tmp_path, cache_days=30, get=never
    )
    assert got.origin == "manual" and got.note == "manual"
    assert got.source.lower() == f"file {isin.lower()}.csv"
    assert got.frame is not None
    assert got.frame["name"].tolist() == ["Alpha Corp", "Beta SA"]
    assert got.frame["weight"].tolist() == pytest.approx([60.0, 40.0])
    assert not got.frame["residual"].any()


def test_a_manual_file_with_a_forbidden_country_is_skipped(
    example_config: AppConfig, scenario: ReferenceScenario, tmp_path: Path
) -> None:
    isin, cfg = instrument(example_config, "SXR8.DE")
    (tmp_path / "SXR8.csv").write_text(
        MANUAL_CSV.replace("France", "Corea del Sud"), encoding="utf-8"
    )
    diagnostics = Diagnostics()
    with activate(None, scenario.http):
        got = holdings_for_instrument(
            "SXR8.DE",
            isin,
            cfg.holdings_sources,
            holdings_dir=tmp_path,
            cache_days=30,
            reject_countries=["South Korea"],
            diagnostics=diagnostics,
        )
    assert diagnostics.codes() == ["holdings_file_unreadable"]
    assert "South Korea" in diagnostics[0].message
    assert got.origin == "download"  # fell back to the configured sources


# ------------------------------------------------------- static and mix
STATIC = StaticSource(
    name="Top 2",
    note="partial",
    as_of="2025-06-30",
    sector="Information Technology",
    holdings=[
        StaticHolding(name="Alpha Corp", country="United States", weight=30.0),
        StaticHolding(name="Beta SA", country="France", weight=20.0),
    ],
    residuals=[("United States", 40.0), ("Other countries", 10.0)],
)


def test_static_source_has_residual_rows_and_a_date() -> None:
    fetched = fetch_source(STATIC)
    frame = fetched.table.with_residual()
    assert fetched.as_of == "2025-06-30"
    assert frame["weight"].sum() == pytest.approx(100.0)
    assert frame["residual"].tolist() == [False, False, True, True]
    assert frame["name"].tolist()[2:] == [
        "(other holdings not itemised - United States)",
        "(other holdings not itemised - Other countries)",
    ]
    assert set(frame["sector"]) == {"Information Technology"}


def test_static_is_never_cached(tmp_path: Path) -> None:
    got = holdings_for_instrument(
        "A.DE", "IE0000000001", [STATIC], holdings_dir=tmp_path, cache_days=30, get=never
    )
    assert got.origin == "static" and got.note == "partial" and got.as_of == "2025-06-30"
    assert not (tmp_path / "cache").exists()


def test_mix_scales_the_parts() -> None:
    other = StaticSource(
        holdings=[StaticHolding(name="Gamma", country="Japan", weight=100.0)], sector=None
    )
    mix = MixSource(parts=[MixPart(source=STATIC, weight=0.75), MixPart(source=other, weight=0.25)])
    fetched = fetch_source(mix)
    frame = fetched.table.with_residual()
    assert frame["weight"].sum() == pytest.approx(100.0)
    assert frame["weight"].tolist() == pytest.approx([22.5, 15.0, 30.0, 7.5, 25.0])
    assert frame["residual"].tolist() == [False, False, True, True, False]
    assert fetched.as_of == "2025-06-30"
