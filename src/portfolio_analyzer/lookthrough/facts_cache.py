"""A JSON file that remembers the fund facts so each fund is asked about once.

The facts are a hint (see :func:`~portfolio_analyzer.lookthrough.issuers.etfcompare.fund_facts`),
so every problem here degrades to "ask again": an unreadable file is ignored,
an entry past its time-to-live is refetched, a failed lookup is not stored
(it may be a passing network error) and a failed write is silent.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from portfolio_analyzer.lookthrough.issuers.etfcompare import FundFacts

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
            self._save(entries)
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
            self._entries = {}
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = None
            if isinstance(raw, dict):
                self._entries = {k: v for k, v in raw.items() if isinstance(v, dict)}
        return self._entries

    def _save(self, entries: dict[str, dict[str, object]]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=self.path.name, suffix=".tmp", dir=self.path.parent
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(dict(sorted(entries.items())), fh, indent=2, sort_keys=True)
                    fh.write("\n")
                os.replace(tmp_name, self.path)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except OSError:
            pass
