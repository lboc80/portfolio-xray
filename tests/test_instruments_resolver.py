"""ISIN → ticker resolution (overrides, cache, OpenFIGI) and quote currency.

All HTTP goes through :class:`FakeOpenFigi` installed on ``requests.post``;
sockets are disabled for the whole suite.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from portfolio_analyzer.config.models import AppConfig, InstrumentConfig, OpenFigiConfig
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.instruments import (
    IsinResolver,
    overrides_from_config,
    quote_currency,
)
from portfolio_analyzer.instruments.resolver import API_KEY_HEADER, OPENFIGI_MAPPING_URL
from portfolio_analyzer.testing.openfigi_fake import FakeOpenFigi, install

# Fictitious identifiers: the tests never depend on real listings.
WORLD = "IE00B4L5Y983"
SP500 = "IE00B5BMR087"
US_ONLY = "US0000000001"
UNKNOWN = "XX0000000009"

MULTI_LISTED = {
    WORLD: [
        {"ticker": "EUNL", "exchCode": "GY", "securityType": "ETP", "name": "World"},
        {"ticker": "SWDA", "exchCode": "LN", "securityType": "ETP", "name": "World"},
        {"ticker": "WRLD", "exchCode": "UW", "securityType": "ETP", "name": "World"},
        {"ticker": "SWDA", "exchCode": "IM", "securityType": "ETP", "name": "World"},
    ],
    US_ONLY: [
        {"ticker": "SPY", "exchCode": "UP", "securityType": "ETP", "name": "S&P"},
        {"ticker": "SPY", "exchCode": "US", "securityType": "ETP", "name": "S&P"},
    ],
}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeOpenFigi:
    fake = FakeOpenFigi(MULTI_LISTED)
    install(monkeypatch, fake)
    return fake


def make(**kwargs: Any) -> IsinResolver:
    """Resolver with fresh diagnostics and an empty environment by default."""
    kwargs.setdefault("environ", {})
    kwargs.setdefault("diagnostics", Diagnostics())
    return IsinResolver(OpenFigiConfig(), **kwargs)


# ------------------------------------------------------------- overrides
def test_override_wins_without_any_request(fake: FakeOpenFigi) -> None:
    resolver = make(overrides={WORLD: "EUNL.DE"})
    assert resolver.resolve(WORLD) == "EUNL.DE"
    assert fake.calls == []
    assert resolver.diagnostics.codes() == []


def test_overrides_from_example_config(example_config: AppConfig, fake: FakeOpenFigi) -> None:
    overrides = overrides_from_config(example_config)
    assert overrides == {
        "IE00B4L5Y983": "EUNL.DE",
        "IE00B5BMR087": "SXR8.DE",
        "IE00BKM4GZ66": "IS3N.DE",
        "LU0274209237": "XMEU.DE",
        "IE00BF4RFH31": "IUSN.DE",
        "IE00B3WJKG14": "QDVE.DE",
        "LU0290358497": "XEON.DE",
        "IE00BP3QZ601": "IS3Q.DE",
    }
    resolver = make(overrides=overrides)
    assert resolver.resolve_many(overrides) == overrides
    for isin, ticker in overrides.items():
        assert resolver.resolve(isin) == ticker
    assert fake.calls == []
    assert resolver.diagnostics.codes() == []


def test_overrides_from_config_skips_instruments_without_ticker() -> None:
    config = AppConfig(
        instruments={
            WORLD: InstrumentConfig(ticker="EUNL.DE"),
            SP500: InstrumentConfig(),
        }
    )
    assert overrides_from_config(config) == {WORLD: "EUNL.DE"}


# -------------------------------------------------------------- OpenFIGI
def test_preferred_exchange_wins(fake: FakeOpenFigi) -> None:
    resolver = make()
    assert resolver.resolve(WORLD) == "SWDA.MI"
    assert len(fake.calls) == 1
    url, body, headers = fake.calls[0]
    assert url == OPENFIGI_MAPPING_URL
    assert body == [{"idType": "ID_ISIN", "idValue": WORLD}]
    assert headers == {"Content-Type": "application/json"}
    assert resolver.diagnostics.codes() == []


def test_custom_preference_order(fake: FakeOpenFigi) -> None:
    assert make(preferred_exchanges=("GY",)).resolve(WORLD) == "EUNL.DE"
    assert make(preferred_exchanges=("LN", "GY")).resolve(WORLD) == "SWDA.L"
    assert make(preferred_exchanges=("gy",)).resolve(WORLD) == "EUNL.DE"


def test_us_exchange_has_no_suffix(fake: FakeOpenFigi) -> None:
    resolver = make()
    assert resolver.resolve(US_ONLY) == "SPY"
    assert resolver.diagnostics.codes() == []


def test_unknown_isin_is_unresolved(fake: FakeOpenFigi) -> None:
    resolver = make()
    assert resolver.resolve(UNKNOWN) is None
    assert resolver.diagnostics.codes() == ["resolver_unresolved"]
    diag = resolver.diagnostics[0]
    assert diag.context["isin"] == UNKNOWN
    assert diag.context["exchange_codes"] == []


def test_no_preferred_exchange_is_unresolved(fake: FakeOpenFigi) -> None:
    resolver = make(preferred_exchanges=("FP",))
    assert resolver.resolve(WORLD) is None
    assert resolver.diagnostics.codes() == ["resolver_unresolved"]
    assert resolver.diagnostics[0].context["exchange_codes"] == ["GY", "LN", "UW", "IM"]


def test_unknown_suffix_is_not_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOpenFigi({WORLD: [{"ticker": "XYZ", "exchCode": "ZZ"}]})
    install(monkeypatch, fake)
    resolver = make(preferred_exchanges=("ZZ", "IM"))
    assert resolver.resolve(WORLD) is None
    assert resolver.diagnostics.codes() == ["resolver_unresolved"]


@pytest.mark.parametrize("status", [500, 429, 404])
def test_http_error(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    fake = FakeOpenFigi(MULTI_LISTED, status_code=status)
    install(monkeypatch, fake)
    resolver = make()
    assert resolver.resolve(WORLD) is None
    assert resolver.diagnostics.codes() == ["resolver_error"]
    diag = resolver.diagnostics[0]
    assert str(status) in diag.message
    assert diag.context["status"] == status
    assert len(fake.calls) == 1  # no retry loop


def test_transport_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOpenFigi(MULTI_LISTED, exception=ConnectionError("boom"))
    install(monkeypatch, fake)
    resolver = make()
    assert resolver.resolve(WORLD) is None
    assert resolver.diagnostics.codes() == ["resolver_error"]
    assert "boom" in resolver.diagnostics[0].message


@pytest.mark.parametrize("body", ["not json", '{"data": []}', "[]", "[1]"])
def test_malformed_body(monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    fake = FakeOpenFigi(MULTI_LISTED, raw_text=body)
    install(monkeypatch, fake)
    resolver = make()
    assert resolver.resolve(WORLD) is None
    assert resolver.diagnostics.codes() == ["resolver_error"]


def test_exception_message_never_contains_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOpenFigi(MULTI_LISTED, exception=RuntimeError("header X-OPENFIGI-APIKEY=secret-k"))
    install(monkeypatch, fake)
    resolver = make(environ={"OPENFIGI_API_KEY": "secret-k"})
    assert resolver.resolve(WORLD) is None
    assert "secret-k" not in resolver.diagnostics[0].message


def test_explicit_post_callable_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    patched = FakeOpenFigi(MULTI_LISTED)
    install(monkeypatch, patched)
    explicit = FakeOpenFigi(MULTI_LISTED)
    resolver = make(post=explicit.post)
    assert resolver.resolve(WORLD) == "SWDA.MI"
    assert len(explicit.calls) == 1
    assert patched.calls == []


# ---------------------------------------------------------------- API key
def test_api_key_header_only_when_env_var_present(fake: FakeOpenFigi) -> None:
    make(environ={"OPENFIGI_API_KEY": "k"}).resolve(WORLD)
    make(environ={}).resolve(WORLD)
    make(environ={"OTHER": "k"}).resolve(WORLD)
    assert fake.calls[0][2] == {"Content-Type": "application/json", API_KEY_HEADER: "k"}
    assert fake.calls[1][2] == {"Content-Type": "application/json"}
    assert fake.calls[2][2] == {"Content-Type": "application/json"}


def test_api_key_env_name_from_config(fake: FakeOpenFigi) -> None:
    config = OpenFigiConfig(api_key_env="MY_FIGI_KEY")
    resolver = IsinResolver(config, environ={"MY_FIGI_KEY": "k2", "OPENFIGI_API_KEY": "wrong"})
    resolver.resolve(WORLD)
    assert fake.calls[0][2] is not None
    assert fake.calls[0][2][API_KEY_HEADER] == "k2"


def test_api_key_from_default_environ(fake: FakeOpenFigi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENFIGI_API_KEY", "from-env")
    IsinResolver(OpenFigiConfig()).resolve(WORLD)
    monkeypatch.delenv("OPENFIGI_API_KEY")
    IsinResolver(OpenFigiConfig()).resolve(WORLD)
    assert fake.calls[0][2] == {"Content-Type": "application/json", API_KEY_HEADER: "from-env"}
    assert fake.calls[1][2] == {"Content-Type": "application/json"}


# --------------------------------------------------------------- disabled
def test_disabled_config_makes_no_call(fake: FakeOpenFigi) -> None:
    resolver = IsinResolver(OpenFigiConfig(enabled=False), overrides={SP500: "SXR8.DE"})
    assert resolver.resolve(WORLD) is None
    assert resolver.resolve(SP500) == "SXR8.DE"
    assert fake.calls == []
    assert "resolver_error" not in resolver.diagnostics.codes()
    assert "resolver_unresolved" not in resolver.diagnostics.codes()
    assert resolver.diagnostics.codes() == ["resolver_disabled"]


# ------------------------------------------------------------------ cache
def test_cache_round_trip(fake: FakeOpenFigi, tmp_path: Path) -> None:
    cache = tmp_path / "nested" / "tickers.json"
    first = make(cache_file=cache)
    assert first.resolve(WORLD) == "SWDA.MI"
    assert first.resolve(UNKNOWN) is None
    assert len(fake.calls) == 2
    assert json.loads(cache.read_text(encoding="utf-8")) == {WORLD: "SWDA.MI"}

    second = make(cache_file=cache)
    assert second.resolve(WORLD) == "SWDA.MI"
    assert len(fake.calls) == 2
    assert second.diagnostics.codes() == []
    assert not [p for p in cache.parent.iterdir() if p.suffix == ".tmp"]


def test_cache_file_from_config(fake: FakeOpenFigi, tmp_path: Path) -> None:
    cache = tmp_path / "tickers.json"
    config = OpenFigiConfig(cache_file=str(cache))
    resolver = IsinResolver(config, environ={})
    assert resolver.cache_file == cache
    resolver.resolve(US_ONLY)
    assert json.loads(cache.read_text(encoding="utf-8")) == {US_ONLY: "SPY"}


def test_cache_is_reused_within_one_instance(fake: FakeOpenFigi) -> None:
    resolver = make()
    assert resolver.resolve(WORLD) == "SWDA.MI"
    assert resolver.resolve(WORLD) == "SWDA.MI"
    assert len(fake.calls) == 1


def test_corrupt_cache_is_ignored(fake: FakeOpenFigi, tmp_path: Path) -> None:
    cache = tmp_path / "tickers.json"
    cache.write_text("{not json", encoding="utf-8")
    resolver = make(cache_file=cache)
    assert resolver.resolve(WORLD) == "SWDA.MI"
    assert resolver.diagnostics.codes() == ["resolver_cache_ignored"]
    assert resolver.diagnostics[0].context["path"] == str(cache)
    assert len(fake.calls) == 1
    # The successful answer replaces the corrupt file.
    assert json.loads(cache.read_text(encoding="utf-8")) == {WORLD: "SWDA.MI"}


def test_cache_with_wrong_shape_is_ignored(fake: FakeOpenFigi, tmp_path: Path) -> None:
    cache = tmp_path / "tickers.json"
    cache.write_text(json.dumps([WORLD, "SWDA.MI"]), encoding="utf-8")
    resolver = make(cache_file=cache)
    assert resolver.resolve(WORLD) == "SWDA.MI"
    assert resolver.diagnostics.codes() == ["resolver_cache_ignored"]


def test_override_does_not_reach_cache_or_network(fake: FakeOpenFigi, tmp_path: Path) -> None:
    cache = tmp_path / "tickers.json"
    cache.write_text(json.dumps({WORLD: "STALE.MI"}), encoding="utf-8")
    resolver = make(overrides={WORLD: "EUNL.DE"}, cache_file=cache)
    assert resolver.resolve(WORLD) == "EUNL.DE"
    assert fake.calls == []
    assert json.loads(cache.read_text(encoding="utf-8")) == {WORLD: "STALE.MI"}


# --------------------------------------------------------------- batching
def _many(n: int) -> list[str]:
    return [f"XS{i:09d}0" for i in range(n)]


def test_resolve_many_batches_of_ten_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    isins = _many(25)
    fake = FakeOpenFigi({i: [{"ticker": f"T{n}", "exchCode": "IM"}] for n, i in enumerate(isins)})
    install(monkeypatch, fake)
    resolver = make()
    result = resolver.resolve_many(isins)
    assert len(fake.calls) == 3
    assert [len(call[1]) for call in fake.calls] == [10, 10, 5]
    assert result == {i: f"T{n}.MI" for n, i in enumerate(isins)}
    assert resolver.diagnostics.codes() == []


def test_resolve_many_batches_of_hundred_with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    isins = _many(25)
    fake = FakeOpenFigi({i: [{"ticker": "T", "exchCode": "GY"}] for i in isins})
    install(monkeypatch, fake)
    resolver = make(environ={"OPENFIGI_API_KEY": "k"})
    result = resolver.resolve_many(isins)
    assert len(fake.calls) == 1
    assert len(fake.calls[0][1]) == 25
    assert all(v == "T.DE" for v in result.values())


def test_resolve_many_mixes_sources_and_keeps_every_key(fake: FakeOpenFigi) -> None:
    resolver = make(overrides={SP500: "SXR8.DE"})
    result = resolver.resolve_many([SP500, WORLD, UNKNOWN, WORLD, US_ONLY])
    assert result == {SP500: "SXR8.DE", WORLD: "SWDA.MI", UNKNOWN: None, US_ONLY: "SPY"}
    assert len(fake.calls) == 1
    assert [job["idValue"] for job in fake.calls[0][1]] == [WORLD, UNKNOWN, US_ONLY]
    assert resolver.diagnostics.codes() == ["resolver_unresolved"]


def test_resolve_many_empty(fake: FakeOpenFigi) -> None:
    assert make().resolve_many([]) == {}
    assert fake.calls == []


# --------------------------------------------------------- quote currency
@pytest.mark.parametrize(
    ("ticker", "currency"),
    [
        ("SPY", "USD"),
        ("IWVL.L", "USD"),
        ("EUNL.DE", "EUR"),
        ("SWDA.MI", "EUR"),
        ("CW8.PA", "EUR"),
        ("IWDA.AS", "EUR"),
        ("EUNL.F", "EUR"),
        ("CHSPI.SW", "CHF"),
        ("ABC.XX", "EUR"),
        ("eunl.de", "EUR"),
    ],
)
def test_quote_currency_suffix_rules(ticker: str, currency: str) -> None:
    assert quote_currency(ticker) == currency


def test_quote_currency_override_wins() -> None:
    overrides = {"IWVL.L": "GBP", "SPY": "EUR"}
    assert quote_currency("IWVL.L", overrides) == "GBP"
    assert quote_currency("SPY", overrides) == "EUR"
    assert quote_currency("EUNL.DE", overrides) == "EUR"
    assert quote_currency("IWVL.L", {}) == "USD"
    assert quote_currency("IWVL.L", None) == "USD"
