"""The fund-facts cache: one lookup per fund, with expiry and tolerance."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from portfolio_analyzer.lookthrough.facts_cache import CachedFacts
from portfolio_analyzer.lookthrough.issuers.etfcompare import FundFacts

ISIN = "IE0000000009"
FACTS = FundFacts("A fund", "Equity, World", "An index", "2010-01-01")


class Source:
    def __init__(self, answer: FundFacts | None = FACTS) -> None:
        self.answer = answer
        self.calls: list[str] = []

    def __call__(self, isin: str) -> FundFacts | None:
        self.calls.append(isin)
        return self.answer


class Clock:
    def __init__(self) -> None:
        self.t = datetime(2026, 1, 1)

    def __call__(self) -> datetime:
        return self.t


def test_a_fund_is_asked_once_even_across_runs(tmp_path: Path) -> None:
    path = tmp_path / "holdings" / "facts.json"
    first, clock = Source(), Clock()
    assert CachedFacts(path, 30, first, clock)(ISIN) == FACTS
    second = Source()
    assert CachedFacts(path, 30, second, clock)(ISIN) == FACTS  # a new run
    assert first.calls == [ISIN] and second.calls == []


def test_an_expired_entry_is_fetched_again(tmp_path: Path) -> None:
    path, clock, source = tmp_path / "facts.json", Clock(), Source()
    facts = CachedFacts(path, 30, source, clock)
    facts(ISIN)
    clock.t += timedelta(days=31)
    facts(ISIN)
    assert source.calls == [ISIN, ISIN]


def test_a_failed_lookup_is_not_remembered(tmp_path: Path) -> None:
    path, source = tmp_path / "facts.json", Source(answer=None)
    facts = CachedFacts(path, 30, source)
    assert facts(ISIN) is None
    source.answer = FACTS  # the service is back
    assert facts(ISIN) == FACTS
    assert source.calls == [ISIN, ISIN]


def test_an_unreadable_or_odd_file_is_ignored(tmp_path: Path) -> None:
    path, source = tmp_path / "facts.json", Source()
    path.write_text("{not json", encoding="utf-8")
    assert CachedFacts(path, 30, source)(ISIN) == FACTS
    path.write_text('{"IE0000000009": {"stored_at": "yesterday", "facts": 3}}', encoding="utf-8")
    assert CachedFacts(path, 30, source)(ISIN) == FACTS
    assert source.calls == [ISIN, ISIN]


def test_an_unwritable_location_does_not_break_the_lookup(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")  # a file where a directory is needed
    assert CachedFacts(blocker / "facts.json", 30, Source())(ISIN) == FACTS
