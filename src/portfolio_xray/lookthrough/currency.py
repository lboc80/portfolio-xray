"""Approximate currency exposure of a fund from the countries it holds.

A company's listing country is a proxy for the currency it is priced in: the
exposure of a fund is the share of its holdings per currency bucket. The
buckets are those of ``instruments.<ISIN>.currency_exposure``: ``USD``,
``EUR``, ``JPY``, ``GBP``, ``CHF``, ``CAD``, ``EM`` (emerging markets,
whatever their currency) and ``OTHER``.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["CURRENCY_OF_COUNTRY", "currency_of", "exposure_from_holdings"]

_EURO = (
    "Austria",
    "Belgium",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "Ireland",
    "Italy",
    "Luxembourg",
    "Netherlands",
    "Portugal",
    "Spain",
)
_EMERGING = (
    "Argentina",
    "Brazil",
    "Chile",
    "China",
    "Colombia",
    "Czech Republic",
    "Egypt",
    "Hungary",
    "India",
    "Indonesia",
    "Kuwait",
    "Malaysia",
    "Mexico",
    "Peru",
    "Philippines",
    "Poland",
    "Qatar",
    "Saudi Arabia",
    "South Africa",
    "South Korea",
    "Taiwan",
    "Thailand",
    "Turkey",
    "United Arab Emirates",
    "Vietnam",
)

CURRENCY_OF_COUNTRY: dict[str, str] = {
    "United States": "USD",
    "Bermuda": "USD",
    "Cayman Islands": "USD",
    "Japan": "JPY",
    "United Kingdom": "GBP",
    "Switzerland": "CHF",
    "Canada": "CAD",
    **dict.fromkeys(_EURO, "EUR"),
    **dict.fromkeys(_EMERGING, "EM"),
}
"""Canonical country name (see ``lookthrough.normalize``) → currency bucket;
a country not listed (Australia, Sweden, Hong Kong, unknown…) is ``OTHER``."""


def currency_of(country: str) -> str:
    return CURRENCY_OF_COUNTRY.get(country, "OTHER")


def exposure_from_holdings(frame: pd.DataFrame) -> dict[str, float]:
    """Currency bucket → fraction of the fund (sums to 1), from a holdings
    frame with ``country`` and ``weight`` columns (residual rows included)."""
    weights = frame["weight"].astype(float)
    total = float(weights.sum())
    if total <= 0:
        return {}
    buckets = frame["country"].map(currency_of)
    shares = weights.groupby(buckets).sum() / total
    return {str(k): float(v) for k, v in shares.items() if v > 0}
