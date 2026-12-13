"""Fake OpenFIGI mapping endpoint for tests (no sockets).

:class:`FakeOpenFigi` stands in for ``requests.post`` and reproduces the
shape of ``POST https://api.openfigi.com/v3/mapping`` answers: one item per
job, either ``{"data": [...]}`` or ``{"error": "No identifier found."}``.
It records every call so tests can assert on batching and headers, and it
enforces the job limits (10 without an API key, 100 with one).
"""

from __future__ import annotations

import json as jsonlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import requests

if TYPE_CHECKING:
    import pytest

__all__ = ["FakeOpenFigi", "FakeOpenFigiResponse", "install"]

API_KEY_HEADER = "X-OPENFIGI-APIKEY"
MAX_JOBS_WITHOUT_KEY = 10
MAX_JOBS_WITH_KEY = 100

#: One recorded call: ``(url, json body, headers)``.
RecordedCall = tuple[str, Any, dict[str, str] | None]


@dataclass
class FakeOpenFigiResponse:
    """The subset of ``requests.Response`` the resolver reads."""

    status_code: int = 200
    text: str = ""

    def json(self) -> Any:
        return jsonlib.loads(self.text)


@dataclass
class FakeOpenFigi:
    """In-memory OpenFIGI: ``listings`` maps an ISIN to its exchange entries
    (``{"ticker": "EUNL", "exchCode": "GY", ...}``). Unknown ISINs answer
    ``{"error": "No identifier found."}``. A search by issuer (``BASE_TICKER``)
    answers with the entries listed under the issuer's code. Set ``status_code`` to force an
    HTTP error, ``raw_text`` to force an arbitrary (e.g. malformed) body, or
    ``exception`` to make every call raise."""

    listings: Mapping[str, Sequence[Mapping[str, object]]] = field(default_factory=dict)
    status_code: int = 200
    raw_text: str | None = None
    exception: Exception | None = None
    calls: list[RecordedCall] = field(default_factory=list)

    def post(
        self,
        url: str,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> FakeOpenFigiResponse:
        self.calls.append((url, json, dict(headers) if headers is not None else None))
        if self.exception is not None:
            raise self.exception
        if self.raw_text is not None:
            return FakeOpenFigiResponse(self.status_code, self.raw_text)
        jobs = json if isinstance(json, list) else []
        has_key = bool(headers and headers.get(API_KEY_HEADER))
        limit = MAX_JOBS_WITH_KEY if has_key else MAX_JOBS_WITHOUT_KEY
        if len(jobs) > limit:
            return FakeOpenFigiResponse(
                400, jsonlib.dumps({"error": f"Too many jobs: at most {limit} per request"})
            )
        items: list[dict[str, object]] = []
        for job in jobs:
            entries = (
                self.listings.get(str(job.get("idValue")))
                if isinstance(job, dict) and job.get("idType") in ("ID_ISIN", "BASE_TICKER")
                else None
            )
            if entries:
                items.append({"data": [dict(entry) for entry in entries]})
            else:
                items.append({"error": "No identifier found."})
        return FakeOpenFigiResponse(self.status_code, jsonlib.dumps(items))


def install(monkeypatch: pytest.MonkeyPatch, fake: FakeOpenFigi) -> None:
    """Route ``requests.post`` to ``fake.post`` for the duration of a test."""
    monkeypatch.setattr(requests, "post", fake.post)
