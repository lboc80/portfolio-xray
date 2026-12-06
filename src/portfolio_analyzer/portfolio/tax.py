"""Capital-gains tax on selling funds (legacy ``aliquota``,
``plusvalenza_per_euro`` and ``tasse_vendita``).

Pure arithmetic on the broker's average carrying cost. Losses are not
offset: a fund held at a loss has a zero gain per euro and costs no tax (fund
losses cannot be set against fund gains under Italian rules).
"""

from __future__ import annotations

from collections.abc import Mapping

from portfolio_analyzer.config.models import AppConfig
from portfolio_analyzer.portfolio.schema import Portfolio

__all__ = ["gain_per_euro", "position_gains", "sale_tax", "tax_rate", "tax_rates"]


def gain_per_euro(value: float, cost_basis: float) -> float:
    """Unrealised gain per euro of market value sold; 0 when at a loss or when
    the cost is unknown."""
    if value > 0 and cost_basis > 0:
        return max(0.0, (value - cost_basis) / value)
    return 0.0


def sale_tax(eur_sold: float, gain: float, rate: float) -> float:
    """Tax on the gain realised by selling ``eur_sold`` of a position."""
    return eur_sold * gain * rate


def tax_rate(config: AppConfig, isin: str) -> float:
    """The instrument's own rate, else the model default."""
    own = config.instruments[isin].tax_rate if isin in config.instruments else None
    return config.model.tax_default_rate if own is None else own


def tax_rates(config: AppConfig, isins: Mapping[str, str]) -> dict[str, float]:
    """``{key: rate}`` for ``{key: isin}``."""
    return {key: tax_rate(config, isin) for key, isin in isins.items()}


def position_gains(portfolio: Portfolio, isins: Mapping[str, str]) -> dict[str, float]:
    """``{key: gain per euro}`` for ``{key: isin}``, from ``quantity *
    average_cost`` against the position value."""
    by_isin = {p.isin: p for p in portfolio.positions}
    out: dict[str, float] = {}
    for key, isin in isins.items():
        pos = by_isin.get(isin)
        if pos is None:
            out[key] = 0.0
            continue
        cost = pos.quantity * (pos.average_cost or 0.0)
        out[key] = gain_per_euro(pos.value, cost)
    return out
