"""The holdings of one fund: manual file, disk cache, then the configured
sources in order.

1. A manual file in the holdings folder always wins.
2. For each configured source, a cache entry younger than ``cache_days`` is
   used as is (the data changes monthly); static sources are never cached.
3. Otherwise the source is downloaded. A download is rejected as the wrong
   fund when it holds a country the instrument forbids, or when it differs
   by more than :data:`TURNOVER_LIMIT` from the previous cached file of the
   same source. A rejected or failed source falls through to the next.
4. No source delivers: the fund is reported as unavailable, never guessed.

An instrument with no configured source is looked up by ISIN in
:data:`DEFAULT_CHAIN` when the caller asks for it (``use_default_chain``).

Failures are collected in ``diagnostics``; nothing is printed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd

from portfolio_analyzer.config.models import EtfCompareSource, HoldingsSource, StaticSource
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.lookthrough.base import RESIDUAL_COLUMN, HttpGet, SourceError
from portfolio_analyzer.lookthrough.issuers import fetch_source, local_file
from portfolio_analyzer.lookthrough.normalize import company_key
from portfolio_analyzer.prices.http import http_get

__all__ = [
    "DEFAULT_CHAIN",
    "TURNOVER_LIMIT",
    "FundHoldings",
    "HoldingsCache",
    "holdings_for_instrument",
    "turnover",
]

TURNOVER_LIMIT = 0.8
"""Largest accepted change versus the previous download of the same source,
as the half-sum of absolute weight differences per company (0 = identical,
1 = disjoint): a bigger one is almost surely the wrong file."""

DEFAULT_CHAIN: tuple[HoldingsSource, ...] = (EtfCompareSource(),)
"""Sources tried for an instrument that configures none (the fund's own ISIN
is looked up)."""

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"
_MISSING = "N/D: exact issuer file required in holdings/"
_FAILED = "download failed"

Origin = Literal["manual", "cache", "download", "static", "missing", "failed"]


@dataclass(frozen=True)
class FundHoldings:
    """The outcome of looking up one fund's holdings."""

    frame: pd.DataFrame | None
    """Columns ``name, isin, country, sector, weight, residual`` (weights in
    percent); ``None`` when nothing is available."""
    source: str
    """Label of the source used, or the reason nothing is available."""
    as_of: str | None
    note: str
    """The source's ``note`` (``direct``/``proxy``/``partial``), ``manual``
    for a user file, ``N/D`` when missing."""
    origin: Origin


@dataclass(frozen=True)
class _Cached:
    frame: pd.DataFrame
    as_of: str | None
    stored_at: datetime
    note: str | None = None


class HoldingsCache:
    """Per-source CSV files (plus a JSON sidecar with date, spec and time)
    under ``directory``. An entry made for a different source configuration
    is a miss."""

    def __init__(
        self,
        directory: Path,
        ttl_days: int,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.directory = directory
        self.ttl = timedelta(days=ttl_days)
        self.now = now

    def _paths(self, isin: str, index: int) -> tuple[Path, Path]:
        stem = f"{isin}_{index}"
        return self.directory / f"{stem}.csv", self.directory / f"{stem}.json"

    def load(
        self, isin: str, index: int, spec: str, *, allow_stale: bool = False
    ) -> _Cached | None:
        csv_path, meta_path = self._paths(isin, index)
        if not (csv_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("spec") != spec:
                return None
            stored_at = datetime.strptime(str(meta["stored_at"]), _TIMESTAMP_FORMAT)
            if not allow_stale and self.now() - stored_at > self.ttl:
                return None
            frame = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
            frame["weight"] = frame["weight"].astype(float)
            frame[RESIDUAL_COLUMN] = frame[RESIDUAL_COLUMN].str.lower() == "true"
        except (OSError, ValueError, KeyError):
            return None
        return _Cached(frame, meta.get("as_of") or None, stored_at, meta.get("note") or None)

    def store(
        self,
        isin: str,
        index: int,
        spec: str,
        frame: pd.DataFrame,
        as_of: str | None,
        note: str | None = None,
    ) -> None:
        """Write the entry; a cache that cannot be written is not an error."""
        csv_path, meta_path = self._paths(isin, index)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            frame.to_csv(csv_path, index=False)
            meta = {
                "spec": spec,
                "as_of": as_of or "",
                "note": note or "",
                "stored_at": self.now().strftime(_TIMESTAMP_FORMAT),
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except OSError:
            pass


def turnover(old: pd.DataFrame, new: pd.DataFrame) -> float:
    """Half the sum of absolute weight differences per company, as a fraction
    of 100 (the itemised rows only)."""

    def by_company(frame: pd.DataFrame) -> pd.Series:
        rows = frame[~frame[RESIDUAL_COLUMN].eq(True)]
        keys = rows["name"].map(company_key)
        return rows["weight"].groupby(keys).sum()

    a, b = by_company(old), by_company(new)
    both = pd.concat([a, b], axis=1).fillna(0.0)
    return float((both.iloc[:, 0] - both.iloc[:, 1]).abs().sum() / 200.0)


def _spec(source: HoldingsSource) -> str:
    """Identity of a source for the cache: everything but its display labels."""
    payload = source.model_dump(mode="json", exclude={"name", "note"})
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def holdings_for_instrument(
    ticker: str,
    isin: str,
    sources: Sequence[HoldingsSource],
    *,
    holdings_dir: Path,
    cache_days: int,
    get: HttpGet = http_get,
    now: Callable[[], datetime] = datetime.now,
    reject_countries: Sequence[str] = (),
    use_default_chain: bool = False,
    diagnostics: Diagnostics | None = None,
) -> FundHoldings:
    """The holdings of ``ticker`` (``isin`` names its cache files).

    ``sources`` empty and ``use_default_chain``: the fund is looked up by its
    ISIN in :data:`DEFAULT_CHAIN` instead of being reported as unavailable."""
    diag = diagnostics if diagnostics is not None else Diagnostics()

    manual = local_file.find(holdings_dir, ticker, isin)
    if manual is not None:
        try:
            fetched = local_file.read(manual, reject_countries)
            return FundHoldings(
                fetched.table.with_residual(),
                f"file {manual.name}",
                fetched.as_of,
                "manual",
                "manual",
            )
        except Exception as exc:
            diag.warn(
                "holdings_file_unreadable",
                f"{ticker}: manual file {manual.name} unusable ({exc})",
                ticker=ticker,
                file=manual.name,
                error=str(exc),
            )

    if not sources and use_default_chain:
        sources = DEFAULT_CHAIN
    if not sources:
        diag.warn("holdings_unavailable", f"{ticker}: {_MISSING}", ticker=ticker)
        return FundHoldings(None, _MISSING, None, "N/D", "missing")

    cache = HoldingsCache(holdings_dir / "cache", cache_days, now)
    errors: list[str] = []
    for index, source in enumerate(sources):
        label = source.name or source.type
        note = source.note or ""
        is_static = isinstance(source, StaticSource)
        spec = _spec(source)
        if not is_static:
            hit = cache.load(isin, index, spec)
            if hit is not None:
                as_of = hit.as_of or hit.stored_at.strftime("%Y-%m-%d")
                return FundHoldings(
                    hit.frame, f"{label} (cache)", as_of, note or hit.note or "", "cache"
                )
        try:
            fetched = fetch_source(source, get, isin)
            frame = fetched.table.with_residual()
            local_file.check_countries(frame, reject_countries)
            if not is_static:
                previous = cache.load(isin, index, spec, allow_stale=True)
                if previous is not None:
                    change = turnover(previous.frame, frame)
                    if change > TURNOVER_LIMIT:
                        raise SourceError(
                            f"{change:.0%} of the holdings differ from the previous file: "
                            "probably the wrong fund"
                        )
                cache.store(isin, index, spec, frame, fetched.as_of, fetched.note)
            return FundHoldings(
                frame,
                label,
                fetched.as_of,
                note or fetched.note or "",
                "static" if is_static else "download",
            )
        except Exception as exc:
            errors.append(f"{label}: {str(exc)[:120]}")
    for message in errors:
        diag.warn("holdings_source_failed", f"{ticker}: {message}", ticker=ticker, reason=message)
    return FundHoldings(None, _FAILED, None, "", "failed")
