"""Currency exposure derived from the countries a fund holds."""

from __future__ import annotations

import pandas as pd
import pytest

from portfolio_analyzer.lookthrough.currency import currency_of, exposure_from_holdings
from portfolio_analyzer.lookthrough.issuers.etfcompare import parse_facts


def test_country_to_currency_bucket() -> None:
    assert currency_of("United States") == "USD"
    assert currency_of("Germany") == currency_of("Ireland") == "EUR"
    assert currency_of("Taiwan") == "EM"
    assert currency_of("Sweden") == "OTHER"  # not listed
    assert currency_of("n/a") == "OTHER"


def test_exposure_is_the_weighted_share_per_bucket() -> None:
    frame = pd.DataFrame(
        {
            "country": ["United States", "Japan", "France", "United States", "n/a"],
            "weight": [50.0, 10.0, 15.0, 15.0, 10.0],
        }
    )
    assert exposure_from_holdings(frame) == pytest.approx(
        {"USD": 0.65, "JPY": 0.10, "EUR": 0.15, "OTHER": 0.10}
    )
    assert exposure_from_holdings(frame.iloc[0:0]) == {}


def test_parse_facts() -> None:
    facts = parse_facts(
        {"found": True, "fund": {"name": "X", "investmentFocus": "Money Market, EUR", "index": "I"}}
    )
    assert facts is not None and facts.focus == "Money Market, EUR" and facts.index == "I"
    assert parse_facts({"found": False}) is None
    assert parse_facts("<html>") is None
