"""Canonical country / sector / company names, against the legacy reference."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from portfolio_xray.lookthrough.normalize import (
    FUNDS_SECTOR,
    UNKNOWN,
    canonical_country,
    canonical_sector,
    company_key,
    country_code,
    reclassify_internal_funds,
)

# 1:1 map from the legacy Italian output labels to the canonical English names.
COUNTRY_IT_TO_EN = {
    "Stati Uniti": "United States",
    "Regno Unito": "United Kingdom",
    "Svizzera": "Switzerland",
    "Taiwan": "Taiwan",
    "Francia": "France",
    "Cina": "China",
    "Germania": "Germany",
    "India": "India",
    "Danimarca": "Denmark",
    "Giappone": "Japan",
    "Corea del Sud": "South Korea",
    "Paesi Bassi": "Netherlands",
    "Italia": "Italy",
    "Irlanda": "Ireland",
    "Canada": "Canada",
    "Australia": "Australia",
    "Brasile": "Brazil",
    "Spagna": "Spain",
    "Svezia": "Sweden",
    "Arabia Saudita": "Saudi Arabia",
    "Sudafrica": "South Africa",
}
SECTOR_IT_TO_EN = {
    "Tecnologia": "Information Technology",
    "Beni voluttuari": "Consumer Discretionary",
    "Sanita'": "Health Care",
    "Finanza": "Financials",
    "Comunicazioni": "Communication Services",
    "Beni di prima necessita'": "Consumer Staples",
    "Industria": "Industrials",
    "Energia": "Energy",
    "Materiali": "Materials",
    "Servizi pubblici": "Utilities",
    "Immobiliare": "Real Estate",
    "Fondi (ETF interni)": FUNDS_SECTOR,
}


#: The legacy left the "and" of "& Co" in the key, which split a company between
#: the sources that write it and those that do not: a deliberate difference.
FIXED_KEYS = {"JPMORGAN CHASE AND": "JPMORGAN CHASE", "MERCK AND": "MERCK AND CO"}


def fixed_key(legacy: str) -> str:
    return FIXED_KEYS.get(legacy, legacy)


@pytest.fixture(scope="module")
def rows(reference: dict[str, Any]) -> pd.DataFrame:
    payload = reference["lookthrough"]["rows"]
    return pd.DataFrame(payload["data"], columns=payload["columns"])


def test_company_key_matches_every_legacy_row(rows: pd.DataFrame) -> None:
    detailed = rows[~rows["residuo"]]
    assert len(detailed) > 100
    for name, key in zip(detailed["nome"], detailed["chiave"], strict=True):
        assert company_key(name) == fixed_key(key)


def test_company_key_examples(reference: dict[str, Any]) -> None:
    for name, key in reference["lookthrough"]["company_key_examples"].items():
        assert company_key(name) == key


def test_company_key_never_drops_the_first_word() -> None:
    assert company_key("A") == "A"
    assert company_key("The Inc") == "THE"
    assert company_key("Procter & Gamble Co.") == "PROCTER AND GAMBLE"


def test_legacy_country_labels_map_to_canonical_english(rows: pd.DataFrame) -> None:
    # residual rows ("Altri paesi", ...) carry labels made by the sources, not issuer values
    labels = set(rows.loc[~rows["residuo"], "paese"]) - {"n.d."}
    for label in labels:
        expected = COUNTRY_IT_TO_EN.get(label)
        assert expected is not None, f"no mapping for {label!r}"
        assert canonical_country(label) == expected
        assert canonical_country(expected) == expected  # idempotent


def test_legacy_sector_labels_map_to_canonical_english(rows: pd.DataFrame) -> None:
    labels = set(rows.loc[~rows["residuo"], "settore"]) - {"n.d."}
    for label in labels:
        # an issuer label the legacy does not know ("Unassigned") passes through
        expected = SECTOR_IT_TO_EN.get(label, label)
        assert canonical_sector(label) == expected
        assert canonical_sector(expected) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("USA", "United States"),
        ("us", "United States"),
        ("Korea (South)", "South Korea"),
        ("Korea, Republic of", "South Korea"),
        ("GB", "United Kingdom"),
        ("jp", "Japan"),
        ("Stati Uniti d'America", "United States"),
        ("Corea (Repubblica di)", "South Korea"),
        ("Germania", "Germany"),
        ("Paesi Bassi", "Netherlands"),
        ("", UNKNOWN),
        ("nan", UNKNOWN),
        (None, UNKNOWN),
        (float("nan"), UNKNOWN),
        ("Sconosciuto", UNKNOWN),
        ("Atlantis", "Atlantis"),
    ],
)
def test_country_inputs(raw: object, expected: str) -> None:
    assert canonical_country(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Information Technology", "Information Technology"),
        ("Technology", "Information Technology"),
        ("Tecnologia dell'informazione", "Information Technology"),
        ("Sanità", "Health Care"),
        ("Healthcare", "Health Care"),
        ("Servizi di comunicazione", "Communication Services"),
        ("Beni di consumo di prima necessità", "Consumer Staples"),
        ("Industria (difesa)", "Industrials"),
        ("Sconosciuto", UNKNOWN),
        ("Other", UNKNOWN),
        ("", UNKNOWN),
        ("Crypto", "Crypto"),
    ],
)
def test_sector_inputs(raw: str, expected: str) -> None:
    assert canonical_sector(raw) == expected


def test_country_code() -> None:
    assert country_code("United States") == "USA"
    assert country_code("Norway") == "NOR"


def test_internal_funds_are_reclassified() -> None:
    frame = pd.DataFrame(
        {
            "name": ["ISHARES MSCI INDIA UCITS ETF", "Nippon Building Fund", "APPLE INC"],
            "country": ["Ireland", "Japan", "United States"],
            "sector": ["Financials", "Real Estate", "Information Technology"],
            "residual": [False, False, False],
        }
    )
    out = reclassify_internal_funds(frame)
    assert out["residual"].tolist() == [True, False, False]
    assert out.loc[0, "country"] == "India"
    assert out.loc[0, "sector"] == FUNDS_SECTOR
    assert out.loc[0, "name"].startswith("(internal ETF: ")
    assert out.loc[1, "name"] == "Nippon Building Fund"  # a J-REIT is a company
    assert frame.loc[0, "name"] == "ISHARES MSCI INDIA UCITS ETF"  # input untouched


def test_no_funds_returns_the_frame_unchanged() -> None:
    frame = pd.DataFrame(
        {"name": ["APPLE INC"], "country": ["United States"], "sector": ["x"], "residual": [False]}
    )
    assert reclassify_internal_funds(frame) is frame
