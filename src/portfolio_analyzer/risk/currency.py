"""Currency exposure aggregation (legacy ``run_currency_exposure``, minus the
print/chart: the aggregation loop and the little ``metriche`` dict).
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["exposure", "exposure_metrics"]


def exposure(
    equity_values: Mapping[str, float],
    bond_values: Mapping[str, float],
    currency_map: Mapping[str, Mapping[str, float]],
    min_abs: float = 0.5,
) -> tuple[dict[str, float], list[str]]:
    """Currency exposure of the portfolio (legacy ``run_currency_exposure``'s
    aggregation loop).

    Every ticker of ``equity_values`` with an entry in ``currency_map``
    contributes ``value * share`` to each of its currencies; tickers without
    an entry are returned in ``missing`` (legacy ``mancanti``) and excluded.
    Every bond contributes its full value to ``"EUR"``. Currencies whose
    aggregated exposure has an absolute value at or below ``min_abs`` are
    dropped from the result.
    """
    by_currency: dict[str, float] = {}
    missing: list[str] = []
    for ticker, value in equity_values.items():
        mapping = currency_map.get(ticker)
        if not mapping:
            missing.append(ticker)
            continue
        for currency, share in mapping.items():
            by_currency[currency] = by_currency.get(currency, 0.0) + value * share
    for value in bond_values.values():
        by_currency["EUR"] = by_currency.get("EUR", 0.0) + value
    by_currency = {k: v for k, v in by_currency.items() if abs(v) > min_abs}
    return by_currency, missing


def exposure_metrics(exposure: Mapping[str, float], total_value: float) -> dict[str, float]:
    """USD/EUR/JPY share of the total portfolio value (legacy's ``metriche``
    dict at the end of ``run_currency_exposure``)."""
    return {
        "usd_pct": exposure.get("USD", 0.0) / total_value,
        "eur_pct": exposure.get("EUR", 0.0) / total_value,
        "jpy_pct": exposure.get("JPY", 0.0) / total_value,
    }
