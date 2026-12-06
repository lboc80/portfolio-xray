"""iShares: the CSV behind the "Download Holdings" button.

Since the 2026 redesign of the iShares site the old ``.ajax`` link answers the
fund's HTML page; the button now calls a product-data endpoint that answers
``text/csv``. That endpoint is tried first on two hosts, the old link last in
case it is ever restored. The first answer that parses wins; when all fail the
error lists every host and its reason.
"""

from __future__ import annotations

import re
from urllib.parse import urlencode

from portfolio_analyzer.config.models import IsharesSource
from portfolio_analyzer.lookthrough.base import Fetched, HttpGet, SourceError
from portfolio_analyzer.lookthrough.parse import parse_holdings_table, read_raw_table
from portfolio_analyzer.prices.http import http_get

__all__ = ["as_of_date", "fetch", "looks_like_html"]

_PRODUCT_DATA = "varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document?"
_AS_OF_RE = re.compile(r'holdings as of,?\s*"?([^"\n]+)', re.I)
_TITLE_RE = re.compile(rb"<title>(.*?)</title>", re.I | re.S)


def as_of_date(text: str) -> str | None:
    """The ``Fund Holdings as of`` date in the first lines of the CSV."""
    match = _AS_OF_RE.search(text[:400])
    return match.group(1).strip().strip(",") if match else None


def looks_like_html(content: bytes) -> str | None:
    """``None`` for a data file; otherwise the page title (or ``"?"``) of the
    HTML page the server sent instead."""
    if b"<html" not in content[:500].lower():
        return None
    match = _TITLE_RE.search(content[:3000])
    return match.group(1).decode("utf-8", "replace").strip()[:60] if match else "?"


def _urls(product_id: str, slug: str) -> list[str]:
    params = urlencode(
        {
            "appType": "PRODUCT_PAGE",
            "appSubType": "ISHARES",
            "targetSite": "ishares-uk",
            "locale": "en_GB",
            "portfolioId": product_id,
            "userType": "individual",
            "asOfDate": "",
            "component": "holdings",
        }
    )
    return [
        f"https://www.ishares.com/{_PRODUCT_DATA}{params}",
        f"https://www.blackrock.com/{_PRODUCT_DATA}{params}",
        (
            f"https://www.ishares.com/uk/individual/en/products/{product_id}/"
            f"{slug}/1506575576011.ajax?fileType=csv&fileName=holdings&dataType=fund"
        ),
    ]


def fetch(source: IsharesSource, get: HttpGet = http_get) -> Fetched:
    """Download and parse the holdings of ``source``."""
    pid = str(source.product_id)
    headers = {
        "x-application-id": "pp-ui-csr",
        "Referer": f"https://www.ishares.com/uk/individual/en/products/{pid}/",
    }
    errors: list[str] = []
    for url in _urls(pid, source.slug):
        host = url.split("/")[2]
        try:
            response = get(url, extra_headers=headers)
            title = looks_like_html(response.content)
            if title is not None:
                raise SourceError(f"an HTML page instead of the CSV ('{title}')")
            table = parse_holdings_table(read_raw_table(response.content, "h.csv"))
            return Fetched(table, as_of_date(response.text))
        except Exception as exc:
            errors.append(f"{host}: {str(exc)[:90]}")
    raise SourceError("; ".join(errors))
