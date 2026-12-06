from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.http import UA_HEADERS, http_get
from portfolio_analyzer.prices.justetf import JustEtfProvider
from portfolio_analyzer.testing.fakes import FakeHttp, FakeResponse, activate, justetf_routes
from portfolio_analyzer.testing.scenario import JUSTETF_DOWN, ReferenceScenario, reference_scenario
from portfolio_analyzer.testing.universe import AS_OF

OK_ISIN = "IE00B5BMR087"
DOWN_ISIN = "IE00B4L5Y983"
API = "https://www.justetf.com/api/etfs/"
PROFILE = "https://www.justetf.com/it/etf-profile.html"


@pytest.fixture(scope="module")
def scenario() -> ReferenceScenario:
    return reference_scenario()


def _provider(sleeps: list[float] | None = None, today: date = AS_OF) -> JustEtfProvider:
    sleeps = [] if sleeps is None else sleeps
    return JustEtfProvider(Diagnostics(), today=today, sleep=sleeps.append)


def _api_calls(http: FakeHttp) -> list[tuple[str, dict[str, object]]]:
    return [(u, p) for u, p in http.calls if u.startswith(API)]


def _profile_calls(http: FakeHttp) -> list[tuple[str, dict[str, object]]]:
    return [(u, p) for u, p in http.calls if u.startswith(PROFILE)]


def test_http_get_uses_module_level_requests_get() -> None:
    http = FakeHttp()
    http.add("https://example.test/ok", lambda url, _p: FakeResponse(content=b"body", url=url))
    http.add("https://example.test/empty", lambda url, _p: FakeResponse(content=b"", url=url))
    with activate(None, http):
        r = http_get("https://example.test/ok", extra_headers={"Accept": "text/csv"})
        assert r.content == b"body"
        with pytest.raises(ValueError, match="empty response"):
            http_get("https://example.test/empty")
        with pytest.raises(OSError):
            http_get("https://example.test/missing")
    assert [u for u, _ in http.calls] == [
        "https://example.test/ok",
        "https://example.test/empty",
        "https://example.test/missing",
    ]
    assert UA_HEADERS["User-Agent"].startswith("Mozilla/5.0") and UA_HEADERS["Accept"] == "*/*"


def test_rebased_series_matches_the_synthetic_market(scenario: ReferenceScenario) -> None:
    assert DOWN_ISIN in JUSTETF_DOWN and OK_ISIN not in JUSTETF_DOWN
    sleeps: list[float] = []
    provider = _provider(sleeps)
    with activate(scenario.yahoo, scenario.http):
        got = provider.fetch(OK_ISIN, "max", "1d")
    assert got is not None
    assert got.symbol == OK_ISIN and got.source == "justetf" and got.currency == "EUR"
    assert got.label == "justETF"
    expected = scenario.market.series(OK_ISIN)
    np.testing.assert_allclose(got.series.to_numpy(), expected.to_numpy(), rtol=1e-12)
    assert list(got.series.index) == list(expected.index)
    assert got.series.name == OK_ISIN
    assert provider.diagnostics == []
    assert sleeps == [0.3]
    calls = _api_calls(scenario.http)
    url, params = calls[-1]
    assert url == f"{API}{OK_ISIN}/performance-chart"
    assert params == {
        "locale": "it",
        "currency": "EUR",
        "valuesType": "RELATIVE_CHANGE",
        "reduceData": "false",
        "includeDividends": "true",
        "features": "DIVIDENDS",
        "dateFrom": "2000-01-01",
        "dateTo": "2025-06-30",
    }


def test_failure_retries_warms_up_and_records_a_diagnostic(scenario: ReferenceScenario) -> None:
    sleeps: list[float] = []
    provider = _provider(sleeps)
    before = len(scenario.http.calls)
    with activate(scenario.yahoo, scenario.http):
        assert provider.fetch(DOWN_ISIN, "max", "1d") is None
    new = scenario.http.calls[before:]
    urls = [u for u, _ in new]
    api_url = f"{API}{DOWN_ISIN}/performance-chart"
    profile_url = f"{PROFILE}?isin={DOWN_ISIN}"
    assert urls == [api_url, profile_url, api_url, api_url]
    assert sleeps == [1, 3, 0, 0.3]
    assert provider.diagnostics.codes() == ["justetf_failed"]
    diag = provider.diagnostics[0]
    assert diag.severity == "warning"
    assert diag.context["isin"] == DOWN_ISIN and diag.context["error"] == "HTTP 500"
    assert "HTTP 500" in diag.message and len(diag.context["error"]) <= 80


def test_memoises_successes_and_failures(scenario: ReferenceScenario) -> None:
    sleeps: list[float] = []
    provider = _provider(sleeps)
    with activate(scenario.yahoo, scenario.http):
        first = provider.fetch(OK_ISIN, "max", "1d")
        assert provider.fetch(DOWN_ISIN) is None
        n_calls, n_sleeps = len(scenario.http.calls), len(sleeps)
        again = provider.fetch(OK_ISIN, "max", "1d")
        assert provider.fetch(DOWN_ISIN) is None
        weekly = provider.fetch(OK_ISIN, "5y", "1wk")
    assert len(scenario.http.calls) == n_calls and len(sleeps) == n_sleeps
    assert first is not None and again is not None and weekly is not None
    pd.testing.assert_series_equal(first.series, again.series)
    assert provider.diagnostics.codes() == ["justetf_failed"]


def test_period_and_interval_are_applied(scenario: ReferenceScenario) -> None:
    provider = _provider()
    with activate(scenario.yahoo, scenario.http):
        weekly = provider.fetch(OK_ISIN, "5y", "1wk")
        monthly = provider.fetch(OK_ISIN, "max", "1mo")
        daily = provider.fetch(OK_ISIN, "6mo", "1d")
    assert weekly is not None and monthly is not None and daily is not None
    weekly, monthly, daily = weekly.series, monthly.series, daily.series
    assert all(d.weekday() == 0 for d in weekly.index)
    assert weekly.index[0] >= pd.Timestamp(AS_OF) - pd.DateOffset(years=5) - pd.Timedelta(days=7)
    assert all(d.day == 1 for d in monthly.index)
    full = scenario.market.series(OK_ISIN)
    assert monthly.iloc[-1] == full.iloc[-1] and weekly.iloc[-1] == full.iloc[-1]
    assert daily.index[0] >= pd.Timestamp(AS_OF) - pd.DateOffset(months=6)
    assert daily.index[-1] == pd.Timestamp(AS_OF)


def test_unknown_isin_and_default_today(scenario: ReferenceScenario) -> None:
    http = FakeHttp()
    justetf_routes(http, scenario.market)
    sleeps: list[float] = []
    provider = JustEtfProvider(sleep=sleeps.append)
    with activate(None, http):
        assert provider.fetch("XX0000000000") is None
    assert provider.diagnostics.has("justetf_failed")
    assert len(_api_calls(http)) == 3 and len(_profile_calls(http)) == 1
    assert _api_calls(http)[0][1]["dateTo"] == date.today().isoformat()


def test_parser_edge_cases() -> None:
    from portfolio_analyzer.prices.justetf import _parse_chart

    payload: dict[str, object] = {
        "series": [
            {"date": "2024-01-02", "value": {"raw": 0.0}},
            {"date": "2024-01-01", "value": {"raw": -5.0}},
            {"date": "2024-01-03", "value": {"raw": 10.0}},
            {"date": "2024-01-03", "value": {"raw": 20.0}},
        ],
        "latestQuote": {"raw": 120.0},
    }
    s = _parse_chart(payload, "X")
    assert list(s.index) == list(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    # unsorted input is sorted, duplicate dates keep the last point,
    # the scale is latest quote / last index value in payload order
    np.testing.assert_allclose(s.to_numpy(), [95.0, 100.0, 120.0])
    # fallback to "price", then to a bare scale of 100
    payload["latestQuote"] = None
    payload["price"] = {"raw": 60.0}
    np.testing.assert_allclose(_parse_chart(payload, "X").to_numpy(), [47.5, 50.0, 60.0])
    del payload["price"]
    np.testing.assert_allclose(_parse_chart(payload, "X").to_numpy(), [95.0, 100.0, 120.0])
    with pytest.raises(ValueError, match="empty series"):
        _parse_chart({"series": [{"date": "2024-01-02", "value": {"raw": 0.0}}]}, "X")
    with pytest.raises(ValueError, match="empty series"):
        _parse_chart({}, "X")
