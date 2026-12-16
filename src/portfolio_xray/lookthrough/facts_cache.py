"""A JSON file that remembers the fund facts so each fund is asked about once.

The facts are a hint (see :func:`~portfolio_xray.lookthrough.issuers.etfcompare.fund_facts`),
so every problem here degrades to "ask again": an unreadable file is ignored,
an entry past its time-to-live is refetched, a failed lookup is not stored
(it may be a passing network error) and a failed write is silent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from portfolio_xray.json_store import read_entries, write_entries
from portfolio_xray.lookthrough.issuers.etfcompare import FundFacts

__all__ = ["CachedFacts"]


class CachedFacts:
    """``fetch`` (ISIN to facts) with a file in front of it.

    Instances are callable with the same signature as ``fetch``.
    """

    def __init__(
        self,
        path: Path,
        ttl_days: int,
        fetch: Callable[[str], FundFacts | None],
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.path = path
        self.ttl = timedelta(days=ttl_days)
        self.fetch = fetch
        self.now = now
        self._entries: dict[str, dict[str, object]] | None = None

    def __call__(self, isin: str) -> FundFacts | None:
        entries = self._load()
        cached = self._fresh(entries.get(isin))
        if cached is not None:
            return cached
        facts = self.fetch(isin)
        if facts is not None:
            entries[isin] = {"stored_at": self.now().isoformat(), "facts": asdict(facts)}
            write_entries(self.path, entries)
        return facts

    def _fresh(self, entry: dict[str, object] | None) -> FundFacts | None:
        if entry is None:
            return None
        try:
            stored_at = datetime.fromisoformat(str(entry["stored_at"]))
            if self.now() - stored_at > self.ttl:
                return None
            raw = entry["facts"]
            assert isinstance(raw, dict)
            return FundFacts(**{k: str(v) for k, v in raw.items()})
        except (KeyError, ValueError, TypeError, AssertionError):
            return None

    def _load(self) -> dict[str, dict[str, object]]:
        if self._entries is None:
            self._entries = read_entries(self.path)
        return self._entries
