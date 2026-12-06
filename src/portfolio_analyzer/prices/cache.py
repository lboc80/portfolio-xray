"""Price-series cache: in-memory memo plus an optional on-disk layer.

The in-memory layer has the semantics of the legacy ``_CACHE_SERIE`` module
global: one entry per ``(symbol, period, interval)``, failures (``None``)
memoised too, and every hit returns a copy so callers cannot alter the cached
data. The disk layer is new: successful series are written as ``date,value``
CSV files with a JSON sidecar carrying the provenance and the storage time,
and entries older than the TTL are ignored. The clock is injected so tests
can age entries without waiting.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from portfolio_analyzer.prices.base import Interval, Period, PriceSeries

__all__ = ["CacheKey", "SeriesCache", "fetch_through"]

CacheKey = tuple[str, Period, Interval]
"""``(symbol, period, interval)`` — the legacy ``_CACHE_SERIE`` key."""

_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"


def _safe_name(key: CacheKey) -> str:
    """Filesystem-safe file stem for ``key``: sanitised components plus a
    short hash of the exact key, so distinct keys never share a file."""
    symbol, period, interval = key
    raw = f"{symbol}\x1f{'' if period is None else period}\x1f{interval}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    parts = [
        _UNSAFE_RE.sub("_", symbol),
        "none" if period is None else _UNSAFE_RE.sub("_", period),
        _UNSAFE_RE.sub("_", interval),
    ]
    return "__".join(parts) + "-" + digest


def _copy(item: PriceSeries | None) -> PriceSeries | None:
    return None if item is None else replace(item, series=item.series.copy())


class SeriesCache:
    """Memo of :class:`PriceSeries` results keyed by ``(symbol, period, interval)``.

    Parameters
    ----------
    directory:
        Folder for the on-disk layer; ``None`` keeps everything in memory.
    ttl_days:
        Age after which a disk entry is ignored.
    now:
        Clock used to stamp and age disk entries.
    """

    def __init__(
        self,
        directory: Path | None = None,
        ttl_days: int = 1,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.directory = directory
        self.ttl = timedelta(days=ttl_days)
        self.now = now
        self._memory: dict[CacheKey, PriceSeries | None] = {}

    # ------------------------------------------------------------ memo API
    def contains(self, key: CacheKey) -> bool:
        """``True`` when the key is memoised (a cached failure counts) or a
        fresh disk entry exists."""
        if key in self._memory:
            return True
        loaded = self._load_from_disk(key)
        if loaded is None:
            return False
        self._memory[key] = loaded
        return True

    def get(self, key: CacheKey) -> PriceSeries | None:
        """The cached value (a copy) — ``None`` for a memoised failure.

        Raises ``KeyError`` when the key is not cached; use :meth:`contains`
        to tell a cached failure from a miss.
        """
        if key not in self._memory:
            loaded = self._load_from_disk(key)
            if loaded is None:
                raise KeyError(key)
            self._memory[key] = loaded
        return _copy(self._memory[key])

    def put(self, key: CacheKey, value: PriceSeries | None) -> None:
        """Memoise ``value`` (``None`` for a failure); a series is also written
        to disk when a directory is configured, a failure never is."""
        self._memory[key] = value
        if value is not None and self.directory is not None:
            self._write_to_disk(key, value)

    def clear(self) -> None:
        """Forget the in-memory entries (disk files are left in place)."""
        self._memory.clear()

    def get_or_fetch(
        self, key: CacheKey, loader: Callable[[], PriceSeries | None]
    ) -> PriceSeries | None:
        """Return the cached value for ``key`` or call ``loader`` once and
        memoise its result, failures included."""
        if not self.contains(key):
            self.put(key, loader())
        return self.get(key)

    # ------------------------------------------------------------ disk layer
    def _paths(self, key: CacheKey) -> tuple[Path, Path]:
        assert self.directory is not None
        stem = _safe_name(key)
        return self.directory / f"{stem}.csv", self.directory / f"{stem}.json"

    def _write_to_disk(self, key: CacheKey, value: PriceSeries) -> None:
        csv_path, meta_path = self._paths(key)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(
            {
                "date": pd.DatetimeIndex(value.series.index).strftime("%Y-%m-%d"),
                "value": value.series.to_numpy(dtype=float),
            }
        )
        frame.to_csv(csv_path, index=False)
        meta = {
            "symbol": value.symbol,
            "period": key[1],
            "interval": key[2],
            "source": value.source,
            "resolved_symbol": value.resolved_symbol,
            "currency": value.currency,
            "stored_at": self.now().strftime(_TIMESTAMP_FORMAT),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _load_from_disk(self, key: CacheKey) -> PriceSeries | None:
        """The disk entry for ``key`` when present, readable and fresh."""
        if self.directory is None:
            return None
        csv_path, meta_path = self._paths(key)
        if not (csv_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            stored_at = datetime.strptime(str(meta["stored_at"]), _TIMESTAMP_FORMAT)
            if self.now() - stored_at > self.ttl:
                return None
            frame = pd.read_csv(csv_path)
            index = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
            series = pd.Series(frame["value"].to_numpy(dtype=float), index=index)
        except (OSError, ValueError, KeyError):
            return None
        source = meta.get("source")
        resolved = meta.get("resolved_symbol")
        currency = meta.get("currency")
        return PriceSeries(
            series=series,
            symbol=str(meta.get("symbol", key[0])),
            source=str(source) if source is not None else "",
            resolved_symbol=str(resolved) if resolved is not None else None,
            currency=str(currency) if currency is not None else None,
        )


def fetch_through(
    cache: SeriesCache,
    fetch: Callable[[str, Period, Interval], PriceSeries | None],
    symbol: str,
    period: Period = "max",
    interval: Interval = "1d",
) -> PriceSeries | None:
    """``fetch(symbol, period, interval)`` memoised in ``cache`` under the
    legacy ``(symbol, period, interval)`` key."""
    return cache.get_or_fetch((symbol, period, interval), lambda: fetch(symbol, period, interval))
