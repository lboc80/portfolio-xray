"""ISIN → price ticker resolution.

Positions are keyed by ISIN (§4.1 of the architecture); the Yahoo-style
ticker is a resolved attribute. :class:`IsinResolver` answers in this order:

1. explicit overrides from the configuration (``instruments.<ISIN>.ticker``),
   which never trigger a request;
2. a local JSON cache (``sources.openfigi.cache_file``);
3. the OpenFIGI mapping API (``POST https://api.openfigi.com/v3/mapping``),
   choosing the listing on the most preferred exchange and translating the
   OpenFIGI exchange code into the Yahoo suffix with
   :mod:`portfolio_analyzer.instruments.exchanges`.

A bond has no price ticker: its OpenFIGI description (issuer, coupon,
maturity) is kept in :attr:`IsinResolver.bonds` instead, and cached with the
tickers.

The optional OpenFIGI API key is read from the environment variable named by
``sources.openfigi.api_key_env``; it is sent as a request header and never
stored, logged or written to disk. Problems are recorded in a
:class:`~portfolio_analyzer.diagnostics.Diagnostics` rather than printed.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import requests

from portfolio_analyzer.config.models import AppConfig, OpenFigiConfig
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.instruments import exchanges
from portfolio_analyzer.instruments.bonds import has_bond_shape

__all__ = [
    "API_KEY_HEADER",
    "DEFAULT_PREFERRED_EXCHANGES",
    "MAX_JOBS_WITHOUT_KEY",
    "MAX_JOBS_WITH_KEY",
    "OPENFIGI_MAPPING_URL",
    "IsinResolver",
    "overrides_from_config",
]

OPENFIGI_MAPPING_URL = "https://api.openfigi.com/v3/mapping"
API_KEY_HEADER = "X-OPENFIGI-APIKEY"
REQUEST_TIMEOUT_SECONDS = 30
#: OpenFIGI accepts at most this many jobs per request without an API key.
MAX_JOBS_WITHOUT_KEY = 10
#: ... and this many with one.
MAX_JOBS_WITH_KEY = 100
#: OpenFIGI market sectors whose entries may describe a bond.
_BOND_SECTORS = {"Govt", "Corp", "Muni", "Mtge"}
#: Marks a cached value as a bond description rather than a ticker.
_BOND_PREFIX = "bond:"
#: Exchange codes in order of preference when an ISIN is listed on several.
DEFAULT_PREFERRED_EXCHANGES: tuple[str, ...] = (
    "IM",
    "GY",
    "GR",
    "NA",
    "FP",
    "LN",
    "SW",
    "US",
    "UN",
    "UW",
    "UP",
)


def overrides_from_config(app_config: AppConfig) -> dict[str, str]:
    """ISIN → ticker for every instrument with an explicit ``ticker``."""
    return {
        isin: instrument.ticker
        for isin, instrument in app_config.instruments.items()
        if instrument.ticker
    }


class IsinResolver:
    """Resolve ISINs to Yahoo-style tickers (overrides → cache → OpenFIGI)."""

    def __init__(
        self,
        config: OpenFigiConfig,
        overrides: Mapping[str, str] | None = None,
        cache_file: Path | None = None,
        diagnostics: Diagnostics | None = None,
        preferred_exchanges: Sequence[str] = DEFAULT_PREFERRED_EXCHANGES,
        environ: Mapping[str, str] | None = None,
        post: Callable[..., requests.Response] | None = None,
    ) -> None:
        self._config = config
        self._overrides: dict[str, str] = dict(overrides or {})
        if cache_file is not None:
            self._cache_file: Path | None = cache_file
        else:
            self._cache_file = Path(config.cache_file) if config.cache_file else None
        self.diagnostics: Diagnostics = diagnostics if diagnostics is not None else Diagnostics()
        self._rank: dict[str, int] = {}
        for code in preferred_exchanges:
            self._rank.setdefault(code.upper(), len(self._rank))
        self._environ: Mapping[str, str] = environ if environ is not None else os.environ
        self._post = post
        self._cache: dict[str, str] = {}
        self._cache_loaded = False
        self.bonds: dict[str, str] = {}
        """ISIN → OpenFIGI description of the ISINs found to be bonds."""

    # ---------------------------------------------------------------- public
    @property
    def cache_file(self) -> Path | None:
        return self._cache_file

    def resolve(self, isin: str) -> str | None:
        """Ticker for ``isin`` or ``None`` (with a diagnostic explaining why)."""
        return self.resolve_many([isin])[isin]

    def resolve_many(self, isins: Iterable[str]) -> dict[str, str | None]:
        """Resolve several ISINs, querying OpenFIGI in batches for the ones
        neither overridden nor cached. Every requested ISIN is a key of the
        result."""
        result: dict[str, str | None] = {}
        pending: list[str] = []
        queued: set[str] = set()
        for isin in isins:
            if isin in result or isin in queued:
                continue
            override = self._overrides.get(isin)
            if override is not None:
                result[isin] = override
                continue
            cached = self._load_cache().get(isin)
            if cached is not None and cached.startswith(_BOND_PREFIX):
                self.bonds[isin] = cached.removeprefix(_BOND_PREFIX)
                result[isin] = None
                continue
            if cached is not None:
                result[isin] = cached
                continue
            if not self._config.enabled:
                result[isin] = None
                self.diagnostics.info(
                    "resolver_disabled",
                    f"ISIN {isin} has no ticker and OpenFIGI resolution is disabled",
                    isin=isin,
                )
                continue
            pending.append(isin)
            queued.add(isin)

        if pending:
            api_key = self._environ.get(self._config.api_key_env) or None
            batch_size = MAX_JOBS_WITH_KEY if api_key else MAX_JOBS_WITHOUT_KEY
            resolved: dict[str, str] = {}
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                answers = self._query(chunk, api_key)
                result.update(answers)
                resolved.update({k: v for k, v in answers.items() if v is not None})
                resolved.update({k: _BOND_PREFIX + self.bonds[k] for k in chunk if k in self.bonds})
            if resolved:
                self._store(resolved)
        return result

    def search_government_bonds(self, issuer: str, first: date, last: date) -> list[str]:
        """Descriptions of ``issuer``'s government bonds maturing in the window."""
        if not self._config.enabled:
            return []
        job = {
            "idType": "BASE_TICKER",
            "idValue": issuer,
            "securityType2": "Govt",
            "maturity": [first.isoformat(), last.isoformat()],
        }
        api_key = self._environ.get(self._config.api_key_env) or None
        payload = self._post_jobs([job], api_key, [])
        if payload is None or not isinstance(payload[0], dict):
            return []
        entries = payload[0].get("data") or []
        return sorted({str(e["ticker"]) for e in entries if isinstance(e, dict) and "ticker" in e})

    def remember_bond(self, isin: str, description: str) -> None:
        """Record a bond found by other means than its ISIN."""
        self.bonds[isin] = description
        self._store({isin: _BOND_PREFIX + description})

    # --------------------------------------------------------------- OpenFIGI
    def _query(self, isins: Sequence[str], api_key: str | None) -> dict[str, str | None]:
        """One mapping request for at most a batch of ISINs."""
        jobs = [{"idType": "ID_ISIN", "idValue": isin} for isin in isins]
        payload = self._post_jobs(jobs, api_key, isins)
        if payload is None:
            return dict.fromkeys(isins)
        return {isin: self._select(isin, item) for isin, item in zip(isins, payload, strict=True)}

    def _post_jobs(
        self, jobs: list[dict[str, Any]], api_key: str | None, isins: Sequence[str]
    ) -> list[Any] | None:
        """One answer per job, or ``None`` with a diagnostic when the request fails."""
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers[API_KEY_HEADER] = api_key
        post = self._post if self._post is not None else requests.post

        try:
            response = post(
                OPENFIGI_MAPPING_URL,
                json=jobs,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            self._error(f"OpenFIGI request failed: {self._redact(exc, api_key)}", isins)
            return None

        status = getattr(response, "status_code", None)
        if status != 200:
            if status == 429:
                message = "OpenFIGI rate limit reached (HTTP 429); not retried"
            else:
                message = f"OpenFIGI answered HTTP {status}"
            self._error(message, isins, status=status)
            return None

        try:
            payload = response.json()
        except Exception as exc:
            self._error(f"OpenFIGI answer is not JSON: {self._redact(exc, api_key)}", isins)
            return None
        if not isinstance(payload, list) or len(payload) != len(jobs):
            self._error(
                f"OpenFIGI answer is malformed: expected a list of {len(jobs)} items",
                isins,
            )
            return None
        return payload

    def _select(self, isin: str, item: object) -> str | None:
        """Pick the ticker from one response item, or ``None`` with a diagnostic."""
        if not isinstance(item, dict):
            self._error(f"OpenFIGI item for {isin} is malformed", [isin])
            return None
        data = item.get("data")
        if not isinstance(data, list) or not data:
            reason = item.get("error") or item.get("warning") or "no data"
            self.diagnostics.warn(
                "resolver_unresolved",
                f"ISIN {isin} not resolved by OpenFIGI: {reason}",
                isin=isin,
                exchange_codes=[],
            )
            return None

        for entry in data:
            if isinstance(entry, dict) and entry.get("marketSector") in _BOND_SECTORS:
                description = entry.get("ticker")
                if isinstance(description, str) and has_bond_shape(description):
                    self.bonds[isin] = description
                    return None

        seen: list[str] = []
        best: tuple[int, str] | None = None
        for entry in data:
            if not isinstance(entry, dict):
                continue
            code = entry.get("exchCode")
            symbol = entry.get("ticker")
            if not isinstance(code, str) or not isinstance(symbol, str) or not symbol:
                continue
            seen.append(code)
            suffix = exchanges.exchange_suffix(code)
            rank = self._rank.get(code.upper())
            if suffix is None or rank is None:
                continue
            if best is None or rank < best[0]:
                best = (rank, symbol + suffix)
        if best is None:
            self.diagnostics.warn(
                "resolver_unresolved",
                f"ISIN {isin} is listed on {', '.join(seen) or 'no'} exchange(s), "
                "none of them preferred with a known Yahoo suffix",
                isin=isin,
                exchange_codes=seen,
            )
            return None
        return best[1]

    def _error(self, message: str, isins: Sequence[str], **context: Any) -> None:
        self.diagnostics.warn("resolver_error", message, isins=list(isins), **context)

    @staticmethod
    def _redact(exc: BaseException, api_key: str | None) -> str:
        text = f"{type(exc).__name__}: {exc}"
        return text.replace(api_key, "***") if api_key else text

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> dict[str, str]:
        if self._cache_loaded:
            return self._cache
        self._cache_loaded = True
        path = self._cache_file
        if path is None or not path.exists():
            return self._cache
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
            ):
                raise ValueError("expected a JSON object mapping ISIN to ticker")
        except (OSError, ValueError) as exc:
            self.diagnostics.warn(
                "resolver_cache_ignored",
                f"Ignoring unreadable ticker cache {path}: {exc}",
                path=str(path),
            )
            return self._cache
        self._cache = dict(raw)
        return self._cache

    def _store(self, resolved: Mapping[str, str]) -> None:
        cache = self._load_cache()
        cache.update(resolved)
        path = self._cache_file
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(dict(sorted(cache.items())), fh, indent=2, sort_keys=True)
                    fh.write("\n")
                os.replace(tmp_name, path)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except OSError as exc:
            self.diagnostics.warn(
                "resolver_cache_write_failed",
                f"Could not write ticker cache {path}: {exc}",
                path=str(path),
            )
