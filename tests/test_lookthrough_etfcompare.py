"""The etfcompare.eu source and the default holdings chain (no live calls)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from portfolio_analyzer.config.models import EtfCompareSource
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.lookthrough.base import SourceError
from portfolio_analyzer.lookthrough.fetch import holdings_for_instrument
from portfolio_analyzer.lookthrough.issuers import etfcompare, fetch_source
from portfolio_analyzer.testing.fakes import FakeHttp, FakeResponse

ISIN = "IE0000000009"
NOW = datetime(2026, 12, 7, 12, 0, 0)


def row(name: str, weight: float, country: str, sector: str, asset: str = "EQ.STOCK") -> dict:
    return {
        "isin": "",
        "name": name,
        "weight": weight,
        "countryCode": country,
        "gicsSector": sector,
        "assetClass": asset,
    }


def payload(**block: Any) -> dict[str, Any]:
    holdings = {
        "ok": True,
        "source": "Issuer API",
        "coverage": "full",
        "asOf": "2026-10-31",
        "basis": "reported",
        "holdings": [
            row("Apple Inc", 60.0, "US", "Information Technology"),
            row("Nestle SA", 20.0, "CH", "Consumer Staples"),
            row("Toyota Motor Corp", 19.0, "JP", "Consumer Discretionary"),
            row("EUR cash", 1.0, "EU", "", asset="CASH"),
        ],
    }
    holdings.update(block)
    return {"found": True, "fund": {"isin": ISIN}, "holdings": holdings}


def http_with(answer: dict[str, Any] | bytes, status: int = 200) -> FakeHttp:
    http = FakeHttp()
    content = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
    http.add("https://etfcompare.eu/api/fund", lambda url, params: FakeResponse(status, content))
    return http


def test_parse_keeps_equity_rows_and_canonical_names() -> None:
    fetched = etfcompare.parse_response(payload(), ISIN)
    frame = fetched.table.frame
    assert list(frame["name"]) == ["Apple Inc", "Nestle SA", "Toyota Motor Corp"]
    assert list(frame["country"]) == ["United States", "Switzerland", "Japan"]
    assert frame["weight"].sum() == pytest.approx(100.0)
    assert frame["weight"].iloc[0] == pytest.approx(60.0 / 99.0 * 100)
    assert fetched.as_of == "2026-10-31"
    assert fetched.note is None


def test_index_proxy_and_partial_coverage_are_flagged() -> None:
    assert etfcompare.parse_response(payload(basis="index-proxy"), ISIN).note == "proxy"
    assert etfcompare.parse_response(payload(coverage="top10"), ISIN).note == "partial"


@pytest.mark.parametrize(
    "answer",
    [
        {"found": False},
        {"found": True, "holdings": {"ok": False}},
        {"found": True, "holdings": {"ok": True, "holdings": []}},
        payload(holdings=[row("Bond", 5.0, "US", "", asset="FIXED INCOME")]),
        payload(holdings=[row("Apple Inc", 10.0, "US", "")]),  # 10 % in total: too thin
        payload(holdings=[row("A", 90.0, "US", ""), row("B", 90.0, "JP", "")]),  # 180 %
    ],
)
def test_bad_answers_are_rejected(answer: dict[str, Any]) -> None:
    with pytest.raises(SourceError):
        etfcompare.parse_response(answer, ISIN)


def test_fetch_uses_the_instrument_isin_and_rejects_a_html_page() -> None:
    http = http_with(payload())
    fetched = fetch_source(EtfCompareSource(), http.get, ISIN)
    assert len(fetched.table) == 3
    assert http.calls[0][0] == f"https://etfcompare.eu/api/fund?q={ISIN}"
    with pytest.raises(SourceError, match="not JSON"):
        fetch_source(EtfCompareSource(), http_with(b"<html>captcha</html>").get, ISIN)


def lookup(http: FakeHttp, tmp_path: Path, *, default: bool = True) -> Any:
    diag = Diagnostics()
    held = holdings_for_instrument(
        "TSTF",
        ISIN,
        [],
        holdings_dir=tmp_path,
        cache_days=30,
        get=http.get,
        now=lambda: NOW,
        use_default_chain=default,
        diagnostics=diag,
    )
    return held, diag


def test_default_chain_downloads_then_serves_from_the_cache(tmp_path: Path) -> None:
    http = http_with(payload(basis="index-proxy"))
    held, _ = lookup(http, tmp_path)
    assert held.origin == "download"
    assert held.note == "proxy"
    assert held.as_of == "2026-10-31"
    again, _ = lookup(http_with(b"unreachable", status=500), tmp_path)
    assert again.origin == "cache"
    assert again.note == "proxy"  # the note survives the cache


def test_without_the_default_chain_the_fund_is_unavailable(tmp_path: Path) -> None:
    http = http_with(payload())
    held, diag = lookup(http, tmp_path, default=False)
    assert held.origin == "missing" and held.frame is None
    assert http.calls == []
    assert diag.has("holdings_unavailable")


def test_default_chain_failure_is_reported(tmp_path: Path) -> None:
    held, diag = lookup(http_with({"found": False}), tmp_path)
    assert held.origin == "failed" and held.frame is None
    assert diag.has("holdings_source_failed")
