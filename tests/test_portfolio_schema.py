from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from portfolio_analyzer.portfolio import InstrumentType, Portfolio, Position


def pos(isin: str, value: float, qty: float = 10, **kw: object) -> Position:
    return Position(isin=isin, name=f"Instrument {isin}", quantity=qty, value=value, **kw)  # type: ignore[arg-type]


def test_position_validation() -> None:
    p = pos("IE00B4L5Y983", 984.2, qty=10, price=98.42, average_cost=84.1, symbol="EUNL")
    assert p.instrument_type is InstrumentType.UNKNOWN
    assert p.implied_price == pytest.approx(98.42)
    assert p.with_type(InstrumentType.FUND).instrument_type is InstrumentType.FUND
    assert p.instrument_type is InstrumentType.UNKNOWN  # frozen: with_type returns a copy
    with pytest.raises(ValidationError):
        pos("BAD", 1.0)
    with pytest.raises(ValidationError):
        pos("IE00B4L5Y983", 1.0, qty=-1)
    with pytest.raises(ValidationError):
        Position(isin="IE00B4L5Y983", name="x", quantity=1, value=1, extra="no")  # type: ignore[call-arg]
    assert pos("IE00B4L5Y983", 0.0, qty=0).implied_price is None


def test_portfolio_from_positions_derives_cash() -> None:
    positions = [pos("IE00B4L5Y983", 100.0), pos("IT0005547408", 50.0)]
    pf = Portfolio.from_positions(
        positions, total_value=160.0, extraction_date=datetime(2025, 6, 30, 12), source="directa"
    )
    assert pf.cash == pytest.approx(10.0)
    assert pf.positions_value == pytest.approx(150.0)
    assert len(pf) == 2 and [p.isin for p in pf] == ["IE00B4L5Y983", "IT0005547408"]
    assert pf.get("IT0005547408") is not None and pf.get("XX0000000000") is None
    no_total = Portfolio.from_positions(positions)
    assert no_total.total_value == pytest.approx(150.0) and no_total.cash == 0.0


def test_portfolio_consistency_checks() -> None:
    positions = [pos("IE00B4L5Y983", 100.0), pos("IE00B4L5Y983", 1.0)]
    with pytest.raises(ValidationError, match="duplicate ISIN"):
        Portfolio.from_positions(positions)
    with pytest.raises(ValidationError, match="total_value"):
        Portfolio(positions=(pos("IE00B4L5Y983", 100.0),), total_value=90.0, cash=0.0)


def test_sleeves_and_weights() -> None:
    positions = [
        pos("IE00B4L5Y983", 300.0).with_type(InstrumentType.FUND),
        pos("LU0290358497", 100.0).with_type(InstrumentType.FUND),
        pos("IT0005547408", 80.0).with_type(InstrumentType.BOND),
        pos("US0378331005", 20.0).with_type(InstrumentType.STOCK),
        pos("XX0000000001", 5.0),
    ]
    pf = Portfolio.from_positions(positions, total_value=520.0)
    assert [p.isin for p in pf.funds] == ["IE00B4L5Y983", "LU0290358497", "US0378331005"]
    assert [p.isin for p in pf.bonds] == ["IT0005547408"]
    assert [p.isin for p in pf.unknown] == ["XX0000000001"]
    w = pf.weights(InstrumentType.FUND)
    assert w == {"IE00B4L5Y983": pytest.approx(0.75), "LU0290358497": pytest.approx(0.25)}
    assert sum(pf.weights().values()) == pytest.approx(1.0)
    assert pf.values_by_isin(InstrumentType.BOND) == {"IT0005547408": 80.0}
    empty = Portfolio.from_positions([pos("IE00B4L5Y983", 0.0, qty=0)])
    assert empty.weights() == {"IE00B4L5Y983": 0.0}
