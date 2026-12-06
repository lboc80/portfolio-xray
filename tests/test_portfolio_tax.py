"""Capital-gains tax helpers (legacy ``plusvalenza_per_euro``, ``tasse_vendita``)."""

from __future__ import annotations

import pytest

from portfolio_analyzer.portfolio.tax import gain_per_euro, sale_tax


def test_gain_per_euro() -> None:
    assert gain_per_euro(120.0, 100.0) == pytest.approx(1 / 6)
    assert gain_per_euro(80.0, 100.0) == 0.0  # losses are not offset
    assert gain_per_euro(100.0, 0.0) == 0.0  # unknown cost
    assert gain_per_euro(0.0, 100.0) == 0.0


def test_sale_tax() -> None:
    assert sale_tax(1000.0, 0.2, 0.26) == pytest.approx(52.0)
    assert sale_tax(0.0, 0.2, 0.26) == 0.0
