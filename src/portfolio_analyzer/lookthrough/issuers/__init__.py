"""Holdings sources, one module per issuer, behind a single dispatcher."""

from __future__ import annotations

from portfolio_analyzer.config.models import (
    HoldingsSource,
    IsharesSource,
    MixSource,
    SsgaSource,
    StaticSource,
    XtrackersSource,
)
from portfolio_analyzer.lookthrough.base import Fetched, HttpGet
from portfolio_analyzer.lookthrough.issuers import ishares, mix, ssga, static, xtrackers
from portfolio_analyzer.prices.http import http_get

__all__ = ["fetch_source"]


def fetch_source(source: HoldingsSource, get: HttpGet = http_get) -> Fetched:
    """Fetch the holdings of one configured source (raises on failure)."""
    if isinstance(source, IsharesSource):
        return ishares.fetch(source, get)
    if isinstance(source, XtrackersSource):
        return xtrackers.fetch(source, get)
    if isinstance(source, SsgaSource):
        return ssga.fetch(source, get)
    if isinstance(source, StaticSource):
        return static.fetch(source)
    if isinstance(source, MixSource):
        return mix.fetch(source, lambda part: fetch_source(part, get))
    raise ValueError(f"unknown holdings source: {source!r}")  # pragma: no cover
