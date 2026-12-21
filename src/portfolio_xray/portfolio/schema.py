"""Canonical portfolio schema.

Every importer produces a :class:`Portfolio`; every analysis consumes one.
Positions are identified by ISIN. The instrument type is assigned by
``portfolio.aggregate.classify`` from the configuration (an importer only
knows what the portfolio file says), so a freshly imported position is
``InstrumentType.UNKNOWN``.

Monetary amounts are in the portfolio currency (EUR by default). Bond prices
follow the broker convention of *per 100 nominal*; ``value`` is always the
market value of the whole position.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["InstrumentType", "Portfolio", "Position"]


class InstrumentType(str, Enum):
    """What an instrument is, for the purpose of the analyses."""

    FUND = "fund"
    """Equity or money-market fund (ETF): part of the optimised sleeve."""
    BOND = "bond"
    """Fixed-income security priced per 100 nominal: outside the covariance."""
    STOCK = "stock"
    """Single stock: treated like a fund by the price layer."""
    CASH = "cash"
    """Cash balance declared as a position."""
    UNKNOWN = "unknown"
    """Not yet classified (no configuration entry)."""


class Position(BaseModel):
    """One position of the portfolio file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: str = Field(min_length=12, max_length=12, pattern=r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
    name: str
    quantity: float = Field(ge=0)
    value: float
    """Current market value of the position in the portfolio currency."""
    price: float | None = Field(default=None, ge=0)
    """Last price given by the file (per unit; per 100 for bonds)."""
    average_cost: float | None = Field(default=None, ge=0)
    """Average purchase price, same convention as ``price``."""
    currency: str = Field(default="EUR", min_length=3, max_length=3)
    instrument_type: InstrumentType = InstrumentType.UNKNOWN
    symbol: str | None = None
    """Ticker as printed by the broker (informational; identity is the ISIN)."""

    def with_type(self, instrument_type: InstrumentType) -> Position:
        return self.model_copy(update={"instrument_type": instrument_type})

    @property
    def implied_price(self) -> float | None:
        """``value / quantity`` when the broker gives no price."""
        if self.quantity <= 0:
            return None
        return self.value / self.quantity


class Portfolio(BaseModel):
    """A snapshot of holdings plus the totals declared by the broker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    positions: tuple[Position, ...]
    total_value: float
    """Value of the positions plus ``cash``."""
    cash: float = 0.0
    """Cash not represented by a position (``total_value`` minus positions)."""
    extraction_date: datetime | None = None
    """When the positions were extracted (naive, UTC)."""
    label: str | None = None
    """Name of the portfolio given by the input file (shown in the report)."""
    currency: str = Field(default="EUR", min_length=3, max_length=3)
    source: str | None = None
    """Format the snapshot was read from (e.g. ``"standard"``)."""

    @model_validator(mode="after")
    def _check_consistency(self) -> Portfolio:
        isins = [p.isin for p in self.positions]
        duplicates = sorted({i for i in isins if isins.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate ISIN in portfolio: {', '.join(duplicates)}")
        if abs(self.positions_value + self.cash - self.total_value) > 0.01:
            raise ValueError(
                f"total_value {self.total_value:.2f} != positions {self.positions_value:.2f}"
                f" + cash {self.cash:.2f}"
            )
        return self

    # ----------------------------------------------------------------- access
    def __iter__(self) -> Iterator[Position]:  # type: ignore[override]
        return iter(self.positions)

    def __len__(self) -> int:
        return len(self.positions)

    def get(self, isin: str) -> Position | None:
        return next((p for p in self.positions if p.isin == isin), None)

    @property
    def positions_value(self) -> float:
        return sum(p.value for p in self.positions)

    def of_type(self, *types: InstrumentType) -> tuple[Position, ...]:
        return tuple(p for p in self.positions if p.instrument_type in types)

    @property
    def funds(self) -> tuple[Position, ...]:
        return self.of_type(InstrumentType.FUND, InstrumentType.STOCK)

    @property
    def bonds(self) -> tuple[Position, ...]:
        return self.of_type(InstrumentType.BOND)

    @property
    def unknown(self) -> tuple[Position, ...]:
        return self.of_type(InstrumentType.UNKNOWN)

    def values_by_isin(self, *types: InstrumentType) -> dict[str, float]:
        selected = self.of_type(*types) if types else self.positions
        return {p.isin: p.value for p in selected}

    def weights(self, *types: InstrumentType) -> dict[str, float]:
        """Weights within the selected sleeve (sum to one)."""
        values = self.values_by_isin(*types)
        total = sum(values.values())
        if total <= 0:
            return dict.fromkeys(values, 0.0)
        return {k: v / total for k, v in values.items()}

    @classmethod
    def from_positions(
        cls,
        positions: list[Position] | tuple[Position, ...],
        total_value: float | None = None,
        extraction_date: datetime | None = None,
        currency: str = "EUR",
        source: str | None = None,
        label: str | None = None,
    ) -> Portfolio:
        """Build a portfolio deriving ``cash`` from the declared total (or a
        zero-cash portfolio when no total is declared)."""
        positions_value = sum(p.value for p in positions)
        total = positions_value if total_value is None else total_value
        return cls(
            positions=tuple(positions),
            total_value=total,
            cash=total - positions_value,
            extraction_date=extraction_date,
            currency=currency,
            source=source,
            label=label,
        )
