"""Inference of the configuration from the portfolio file alone."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from portfolio_xray.cli import main
from portfolio_xray.config import AppConfig, load_config
from portfolio_xray.config.draft import render_draft
from portfolio_xray.config.models import InstrumentConfig
from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.importers import load_portfolio
from portfolio_xray.instruments.borsa_italiana import BorsaItaliana
from portfolio_xray.instruments.resolver import IsinResolver
from portfolio_xray.lookthrough.issuers.etfcompare import FundFacts
from portfolio_xray.pipeline import run_analysis
from portfolio_xray.portfolio.aggregate import UnknownInstrumentError, classify
from portfolio_xray.portfolio.infer import complete_config, is_bond_like, is_cash_like
from portfolio_xray.portfolio.schema import Portfolio, Position
from portfolio_xray.report.build import build_document
from portfolio_xray.report.model import Callout
from portfolio_xray.testing.fakes import FakeResponse, activate
from portfolio_xray.testing.openfigi_fake import FakeOpenFigi, install
from portfolio_xray.testing.scenario import reference_scenario

WORLD, SMALL, CASH, BOND, GHOST = (
    "IE0000000009",
    "IE0000000017",
    "LU0000000013",
    "IT0000000015",
    "XS0000000019",
)


@pytest.fixture(autouse=True)
def _nothing_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Borsa Italiana lists none of these bonds (see ``test_borsa_italiana``)."""
    monkeypatch.setattr(BorsaItaliana, "_fetch", lambda self, isin: None)


_EXCHANGE_OF_SUFFIX = {".DE": "GY", ".MI": "IM"}


def portfolio() -> Portfolio:
    def pos(isin: str, name: str, value: float) -> Position:
        return Position(isin=isin, name=name, quantity=10, value=value)

    return Portfolio.from_positions(
        [
            pos(WORLD, "TEST WORLD UCITS ETF", 6000.0),
            pos(SMALL, "TEST SMALL CAP UCITS ETF", 3000.0),
            pos(CASH, "TEST EUR OVERNIGHT RATE SWAP", 1000.0),
            pos(BOND, "BTP TEST 2030", 500.0),
            pos(GHOST, "UNLISTED FUND", 400.0),
        ],
        extraction_date=datetime(2026, 1, 1),
    )


def figi(**tickers: str) -> FakeOpenFigi:
    return FakeOpenFigi(
        listings={isin: [{"ticker": t, "exchCode": "GY"}] for isin, t in tickers.items()}
    )


def resolver(fake: FakeOpenFigi, diag: Diagnostics, config: AppConfig) -> IsinResolver:
    return IsinResolver(config.sources.openfigi, diagnostics=diag, post=fake.post)


def test_name_heuristics() -> None:
    assert is_bond_like("BTP VALORE SC GIU27 EUR CUM") and not is_bond_like("ISHARES CORE MSCI")
    assert is_cash_like("XTRACKERS II EUR OVERNIGHT RATE SWAP") and not is_cash_like("MSCI WORLD")


def test_funds_are_inferred_and_unpriceable_lines_left_out() -> None:
    diag = Diagnostics()
    config = AppConfig()
    done = complete_config(
        config,
        portfolio(),
        resolver(figi(**{WORLD: "WRLD", SMALL: "SMLL", CASH: "OVRN"}), diag, config),
        diag,
    )
    assert set(done.instruments) == {WORLD, SMALL, CASH}
    world = done.instruments[WORLD]
    assert (world.ticker, world.label, world.cash_like) == (
        "WRLD.DE",
        "TEST WORLD UCITS ETF",
        False,
    )
    assert done.instruments[CASH].cash_like
    # the sleeve is 10 000: WORLD weighs 60 %, bounds are weight +- delta
    delta = config.model.bounds_delta
    assert world.bounds == pytest.approx((0.6 - delta, 0.6 + delta))
    assert diag.has("bond_not_configured") and diag.has("instrument_unresolved")
    assert done.portfolio.unknown_isin == "warn"
    typed = classify(portfolio(), done, diag)
    assert {p.isin for p in typed.unknown} == {BOND, GHOST}


def test_cash_like_from_the_fund_facts() -> None:
    config = AppConfig()
    diag = Diagnostics()
    focus = {SMALL: "Equity, World", CASH: "Money Market, EUR"}
    asked: list[str] = []

    def facts(isin: str) -> FundFacts | None:
        asked.append(isin)
        return FundFacts("n", focus.get(isin, ""), "", "")

    fake = figi(**{WORLD: "WRLD", SMALL: "SMLL", CASH: "FUND"})
    plain = Portfolio.from_positions(  # the same funds, none with a telling name
        [p.model_copy(update={"name": f"FUND {p.isin}"}) for p in portfolio().positions[:3]]
    )
    done = complete_config(config, plain, resolver(fake, diag, config), diag, facts=facts)
    assert [i for i, c in done.instruments.items() if c.cash_like] == [CASH]
    assert "cash-like by fund facts" in next(
        d.message for d in diag if d.context.get("isin") == CASH and d.code == "instrument_inferred"
    )
    assert CASH in asked


def test_a_young_fund_gets_a_proxy_from_its_index_or_its_market() -> None:
    config = AppConfig()
    diag = Diagnostics()
    known = {  # the portfolio is dated 1 January 2026
        WORLD: FundFacts("n", "Equity, World", "FTSE Global All Cap", "18 August 2025"),
        SMALL: FundFacts("n", "Equity, Europe, Industrials", "Some Defence", "4 March 2025"),
        CASH: FundFacts("n", "Money Market, EUR", "Solactive €STR", "1 June 2025"),
    }
    fake = figi(**{WORLD: "WRLD", SMALL: "SMLL", CASH: "OVRN"})
    done = complete_config(config, portfolio(), resolver(fake, diag, config), diag, known.get)
    world, small, cash = (done.instruments[i] for i in (WORLD, SMALL, CASH))
    assert (world.proxy, world.proxy_fallback) == ("VWRL.AS", "VT")
    assert (small.proxy, small.proxy_fallback) == ("SMEA.MI", "IEUR")
    assert cash.proxy is None  # cash has no history to borrow
    by_code = {d.code: d.context for d in diag if d.code.startswith("proxy_")}
    assert by_code["proxy_by_index"] == {
        "isin": WORLD,
        "name": "TEST WORLD UCITS ETF",
        "months": 5,
        "proxy": "VWRL.AS",
        "matched": "FTSE Global All Cap",
    }
    assert by_code["proxy_by_focus"]["isin"] == SMALL


@pytest.mark.parametrize(
    "facts",
    [
        FundFacts("n", "Equity, World", "MSCI World", "23 July 2019"),  # old enough
        FundFacts("n", "Commodities, Gold", "LBMA Gold", "1 October 2025"),  # no match
        FundFacts("n", "Equity, World", "MSCI World", "recently"),  # no date
        None,  # the service does not know it
    ],
)
def test_no_proxy_without_a_young_fund_on_a_known_index(facts: FundFacts | None) -> None:
    config = AppConfig()
    diag = Diagnostics()
    fake = figi(**{WORLD: "WRLD"})
    done = complete_config(config, portfolio(), resolver(fake, diag, config), diag, lambda _: facts)
    assert done.instruments[WORLD].proxy is None
    assert not diag.has("proxy_by_index") and not diag.has("proxy_by_focus")


def test_a_configured_young_fund_keeps_its_own_proxy() -> None:
    mine = InstrumentConfig(ticker="MINE.MI", bounds=(0.1, 0.9), proxy="MY.PROXY")
    config = AppConfig(instruments={WORLD: mine})
    diag = Diagnostics()
    young = FundFacts("n", "Equity, World", "FTSE All-World", "1 December 2025")
    done = complete_config(
        config, portfolio(), resolver(figi(), diag, config), diag, lambda _: young
    )
    assert done.instruments[WORLD] == mine


def test_a_configured_instrument_is_never_touched() -> None:
    mine = InstrumentConfig(ticker="MINE.MI", bounds=(0.1, 0.9), label="Mine")
    config = AppConfig(instruments={WORLD: mine})
    diag = Diagnostics()
    fake = figi(**{SMALL: "SMLL"})
    done = complete_config(config, portfolio(), resolver(fake, diag, config), diag)
    assert done.instruments[WORLD] == mine
    assert done.instruments[SMALL].ticker == "SMLL.DE"
    assert [job["idValue"] for job in fake.calls[0][1]] == [SMALL, CASH, BOND, GHOST]
    assert done.portfolio.unknown_isin == "error"  # a configured file keeps its strictness
    with pytest.raises(UnknownInstrumentError):
        classify(portfolio(), done, diag)


def test_a_configured_instrument_without_ticker_gets_one() -> None:
    config = AppConfig(instruments={WORLD: InstrumentConfig(bounds=(0.1, 0.9))})
    diag = Diagnostics()
    done = complete_config(
        config, portfolio(), resolver(figi(**{WORLD: "WRLD"}), diag, config), diag
    )
    assert done.instruments[WORLD].ticker == "WRLD.DE"
    assert done.instruments[WORLD].bounds == (0.1, 0.9)
    assert diag.has("ticker_resolved")


def test_complete_config_is_a_no_op_for_a_described_portfolio(examples_dir: Path) -> None:
    from portfolio_xray.config import load_config

    config = load_config(examples_dir / "config.example.yaml").config
    raw = load_portfolio(examples_dir / "example_portfolio.csv")
    fake = FakeOpenFigi()
    diag = Diagnostics()
    assert complete_config(config, raw, resolver(fake, diag, config), diag) is config
    assert fake.calls == []


def world_answer(url: str, params: dict) -> FakeResponse:
    rows = [
        {"name": "Apple Inc", "weight": 70.0, "countryCode": "US", "assetClass": "EQ.STOCK"},
        {"name": "Toyota", "weight": 30.0, "countryCode": "JP", "assetClass": "EQ.STOCK"},
    ]
    body = {"found": True, "fund": {}, "holdings": {"ok": True, "holdings": rows}}
    return FakeResponse(200, json.dumps(body).encode())


@pytest.fixture
def listings(example_config: AppConfig) -> FakeOpenFigi:
    """OpenFIGI answers that map each example ISIN to its configured ticker."""
    entries = {}
    for isin, inst in example_config.instruments.items():
        symbol, _, suffix = str(inst.ticker).partition(".")
        entries[isin] = [{"ticker": symbol, "exchCode": _EXCHANGE_OF_SUFFIX["." + suffix]}]
    # the scenario's Xetra listing of the core fund is delisted; Milan has data
    entries["IE00B4L5Y983"] = [{"ticker": "SWDA", "exchCode": "IM"}]
    return FakeOpenFigi(listings=entries)


def test_pipeline_runs_with_no_configuration(
    listings: FakeOpenFigi, examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    install(monkeypatch, listings)
    scenario = reference_scenario()
    scenario.http.add("https://etfcompare.eu/api/fund?q=IE00B4L5Y983", world_answer)
    with activate(scenario.yahoo, scenario.http):
        result = run_analysis(
            AppConfig(), examples_dir / "example_portfolio.csv", as_of=scenario.as_of
        )
    assert "SWDA.MI" in result.tickers and "XEON.DE" in result.tickers
    assert result.bonds == []  # OpenFIGI does not know the BTP: skipped, not guessed
    assert result.diagnostics.has("bond_not_configured")
    assert result.diagnostics.has("instrument_inferred")
    # the core fund's currencies come from its holdings; the rest has no source
    # in the scenario, so its quote currency is assumed (and said)
    assert result.diagnostics.has("currency_from_holdings")
    assert result.diagnostics.has("currency_assumed_quote")
    assert result.currency_exposure["USD"] > 0 and result.currency_exposure["JPY"] > 0
    assert (tmp_path / "holdings" / "tickers.json").is_file()
    weights = result.mean_variance.weights
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)


CORE = "IE00B4L5Y983"


def test_a_fund_without_prices_is_left_out_and_the_rest_analysed(
    listings: FakeOpenFigi, examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # the first listing OpenFIGI offers for the core fund is the delisted Xetra one
    listings.listings[CORE] = [{"ticker": "EUNL", "exchCode": "GY"}]
    install(monkeypatch, listings)
    scenario = reference_scenario()
    path = examples_dir / "example_portfolio.csv"
    declared = load_portfolio(path)
    core = declared.get(CORE)
    assert core is not None
    with activate(scenario.yahoo, scenario.http):
        result = run_analysis(AppConfig(), path, as_of=scenario.as_of)

    assert "EUNL.DE" not in result.tickers and len(result.tickers) > 1
    assert result.left_out_value >= core.value
    assert result.total_value == pytest.approx(declared.total_value - result.left_out_value)
    note = next(d for d in result.diagnostics if d.code == "fund_without_prices")
    assert note.context["isin"] == CORE
    assert note.context["share"] == f"{core.value / declared.total_value:.1%}"
    # the inferred bounds follow the new weights, so the optimiser can still run
    assert sum(result.mean_variance.weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert not result.diagnostics.has("bounds_recomputed")

    italian = AppConfig(report={"language": "it", "sections": ["risk"]})
    document = build_document(result, italian)
    assert any("Non analizzati" in line for line in document.facts)
    notes = [b.text for b in document.sections[0].blocks if isinstance(b, Callout)]
    assert any(CORE in text and "quindi è esclusa" in text for text in notes)


def test_configured_bounds_are_replaced_only_when_they_cannot_be_met(
    example_config: AppConfig, examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    instruments = {
        isin: inst.model_copy(update={"bounds": (0.0, 0.1)})
        for isin, inst in example_config.instruments.items()
    }
    instruments[CORE] = instruments[CORE].model_copy(
        update={"ticker_alternatives": [], "proxy": None, "proxy_fallback": None}
    )
    config = example_config.model_copy(update={"instruments": instruments})
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        result = run_analysis(config, examples_dir / "example_portfolio.csv", as_of=scenario.as_of)

    assert result.diagnostics.has("fund_without_prices")
    assert result.diagnostics.has("bounds_recomputed")
    assert sum(result.mean_variance.weights.values()) == pytest.approx(1.0, abs=1e-3)


def test_no_fund_with_prices_is_still_an_error(
    examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    scenario = reference_scenario()
    entries = {CORE: [{"ticker": "EUNL", "exchCode": "GY"}]}
    install(monkeypatch, FakeOpenFigi(listings=entries))
    with activate(scenario.yahoo, scenario.http), pytest.raises(ValueError) as caught:
        run_analysis(AppConfig(), examples_dir / "example_portfolio.csv", as_of=scenario.as_of)
    assert "no usable price history for any fund" in str(caught.value)
    assert CORE in str(caught.value)


def test_cli_analyze_without_config(
    listings: FakeOpenFigi, examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    install(monkeypatch, listings)
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        result = CliRunner().invoke(
            main,
            [
                "analyze",
                str(examples_dir / "example_portfolio.csv"),
                "--as-of",
                str(scenario.as_of),
                "--quiet",
            ],
        )
    assert result.exit_code == 0, result.output
    assert "Inferred from the portfolio file" in result.output
    assert "SWDA.MI" in result.output


def test_check_shows_the_inference_and_stops(
    listings: FakeOpenFigi, examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    install(monkeypatch, listings)
    # the fund-facts service is a hint, never a requirement: answer "unknown"
    # instead of letting the test reach for the network
    monkeypatch.setattr(
        "portfolio_xray.lookthrough.issuers.etfcompare.fund_facts", lambda isin: None
    )
    # no price source is faked: reaching the analysis would fail
    result = CliRunner().invoke(
        main, ["analyze", str(examples_dir / "example_portfolio.csv"), "--check"]
    )
    assert result.exit_code == 0, result.output
    assert "Inferred configuration" in result.output
    assert "SWDA.MI" in result.output
    assert "Left out of the analysis" in result.output  # the unconfigured bond
    assert "Nothing was analysed" in result.output


def test_draft_renders_a_config_that_loads_back(tmp_path: Path) -> None:
    config = AppConfig(
        portfolio={"unknown_isin": "warn"},
        instruments={
            WORLD: InstrumentConfig(
                ticker="SWDA.MI", label='Fund: "A" #1', bounds=(0.1234567, 1.0), cash_like=True
            )
        },
    )
    diag = Diagnostics()
    diag.warn("bond_not_configured", f"{BOND} (A bond) looks like a bond")
    text = render_draft(config, {WORLD: "Fund A"}, diag, source="p.csv")
    assert "# Fund A" in text and "Left out of the analysis" in text
    out = tmp_path / "draft.yaml"
    out.write_text(text, encoding="utf-8")
    loaded = load_config(out).config
    assert loaded.instruments[WORLD] == config.instruments[WORLD].model_copy(
        update={"bounds": (0.123, 1.0)}
    )
    assert loaded.portfolio.unknown_isin == "warn"
