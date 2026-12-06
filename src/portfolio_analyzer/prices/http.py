"""Shared HTTP helper (legacy ``_UA`` / ``_http_get``).

A plain ``requests.get`` with a browser-like user agent. ``requests.get`` is
looked up on the module at call time so that
:func:`portfolio_analyzer.testing.fakes.activate` can patch it.
"""

from __future__ import annotations

from collections.abc import Mapping

import requests

__all__ = ["UA_HEADERS", "http_get"]

#: Default request headers (legacy ``_UA``).
UA_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-GB,en;q=0.9,it;q=0.8",
}


def http_get(
    url: str,
    timeout: float = 40,
    extra_headers: Mapping[str, str] | None = None,
) -> requests.Response:
    """GET ``url`` with :data:`UA_HEADERS` (plus ``extra_headers``).

    Raises ``requests.HTTPError`` on a 4xx/5xx status and ``ValueError`` on an
    empty body, like the legacy ``_http_get``.
    """
    r = requests.get(url, headers={**UA_HEADERS, **(extra_headers or {})}, timeout=timeout)
    r.raise_for_status()
    if not r.content:
        raise ValueError("empty response")
    return r
