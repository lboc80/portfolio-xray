"""Shared HTTP helper (legacy ``_UA`` / ``_http_get``).

A plain ``requests.get`` with a browser-like user agent. ``requests.get`` is
looked up on the module at call time so that
:func:`portfolio_analyzer.testing.fakes.activate` can patch it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from urllib.parse import urlsplit

import requests

__all__ = ["MIN_INTERVAL", "THROTTLE", "UA_HEADERS", "HostThrottle", "http_get"]

MIN_INTERVAL = 0.5
"""Seconds between two requests to the same host."""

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


class HostThrottle:
    """Keeps consecutive requests to one host at least ``min_interval`` seconds
    apart, so a run over many funds does not hammer a third-party service.

    The clock and the sleep are injectable so tests need not wait."""

    def __init__(
        self,
        min_interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = min_interval
        self.clock = clock
        self.sleep = sleep
        self._last: dict[str, float] = {}

    def wait(self, url: str) -> None:
        """Block until ``url``'s host may be contacted again, then note the call."""
        host = urlsplit(url).netloc
        last = self._last.get(host)
        if last is not None:
            remaining = self.min_interval - (self.clock() - last)
            if remaining > 0:
                self.sleep(remaining)
        self._last[host] = self.clock()


THROTTLE = HostThrottle(MIN_INTERVAL)
"""Shared by every :func:`http_get` call of the process."""


def http_get(
    url: str,
    timeout: float = 40,
    extra_headers: Mapping[str, str] | None = None,
) -> requests.Response:
    """GET ``url`` with :data:`UA_HEADERS` (plus ``extra_headers``).

    Requests to the same host are spaced by :data:`THROTTLE`.

    Raises ``requests.HTTPError`` on a 4xx/5xx status and ``ValueError`` on an
    empty body, like the legacy ``_http_get``.
    """
    THROTTLE.wait(url)
    r = requests.get(url, headers={**UA_HEADERS, **(extra_headers or {})}, timeout=timeout)
    r.raise_for_status()
    if not r.content:
        raise ValueError("empty response")
    return r
