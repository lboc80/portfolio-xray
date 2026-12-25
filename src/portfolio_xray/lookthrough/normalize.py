"""Canonical names for countries, sectors and companies.

Aggregation keys are **English** names (countries: English short names;
sectors: GICS names); the legacy Italian output labels live in the ``it``
report locale. Italian, German and ISO-2 *inputs* stay recognised here because
they describe the issuer files, not the user's portfolio.
"""

from __future__ import annotations

import re

import pandas as pd

__all__ = [
    "FUNDS_SECTOR",
    "UNKNOWN",
    "canonical_country",
    "canonical_sector",
    "company_key",
    "country_code",
    "reclassify_internal_funds",
]

UNKNOWN = "n/a"
"""Canonical value for a missing country or sector."""

FUNDS_SECTOR = "Funds (internal ETFs)"

# ----------------------------------------------------------------- countries
# input (lower-case) -> canonical English name
_COUNTRY_ALIASES: dict[str, str] = {}


def _register(canonical: str, *aliases: str) -> None:
    _COUNTRY_ALIASES[canonical.lower()] = canonical
    for alias in aliases:
        _COUNTRY_ALIASES[alias] = canonical


for _canonical, _aliases in (
    ("United States", ("usa", "us", "united states of america", "stati uniti")),
    ("Japan", ("jp", "giappone")),
    ("United Kingdom", ("uk", "great britain", "gb", "regno unito")),
    ("China", ("cn", "cina")),
    ("Taiwan", ("tw",)),
    ("Canada", ("ca",)),
    ("France", ("fr", "francia")),
    ("Germany", ("de", "germania")),
    ("Switzerland", ("ch", "svizzera")),
    ("India", ("in",)),
    ("Australia", ("au",)),
    ("South Korea", ("korea (south)", "korea", "korea, republic of", "kr", "corea del sud")),
    ("Netherlands", ("nl", "paesi bassi")),
    ("Sweden", ("se", "svezia")),
    ("Denmark", ("dk", "danimarca")),
    ("Italy", ("it", "italia")),
    ("Spain", ("es", "spagna")),
    ("Hong Kong", ("hk",)),
    ("Brazil", ("br", "brasile")),
    ("Saudi Arabia", ("arabia saudita",)),
    ("South Africa", ("sudafrica",)),
    ("Singapore", ("sg",)),
    ("Finland", ("fi", "finlandia")),
    ("Belgium", ("be", "belgio")),
    ("Norway", ("no", "norvegia")),
    ("Israel", ("il", "israele")),
    ("Ireland", ("ie", "irlanda")),
    ("Mexico", ("messico",)),
    ("Indonesia", ()),
    ("Thailand", ("thailandia",)),
    ("Malaysia", ("malesia",)),
    ("Austria", ("at",)),
    ("Poland", ("pl", "polonia")),
    ("United Arab Emirates", ("emirati arabi uniti",)),
    ("New Zealand", ("nuova zelanda",)),
    ("Portugal", ("pt", "portogallo")),
    ("Turkey", ("turchia",)),
    ("Qatar", ()),
    ("Kuwait", ()),
    ("Philippines", ("filippine",)),
    ("Chile", ("cile",)),
    ("Greece", ("grecia",)),
    ("Peru", ("peru'",)),
    ("Hungary", ("ungheria",)),
    ("Czech Republic", ("rep. ceca",)),
    ("Colombia", ()),
    ("Egypt", ("egitto",)),
    ("Luxembourg", ("lussemburgo",)),
    ("Netherlands Antilles", ("antille olandesi",)),
    ("Bermuda", ()),
    ("Cayman Islands", ("isole cayman",)),
    ("Jersey", ()),
    ("Vietnam", ()),
    ("Argentina", ()),
):
    _register(_canonical, *_aliases)

# Long Italian country names (exports in Italian) -> canonical, matched by prefix.
_COUNTRY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("stati uniti", "United States"),
    ("paesi bassi", "Netherlands"),
    ("olanda", "Netherlands"),
    ("regno unito", "United Kingdom"),
    ("gran bretagna", "United Kingdom"),
    ("corea del sud", "South Korea"),
    ("corea (repubblica", "South Korea"),
    ("repubblica di corea", "South Korea"),
    ("taiwan", "Taiwan"),
    ("hong kong", "Hong Kong"),
    ("cina", "China"),
    ("svizzera", "Switzerland"),
    ("germania", "Germany"),
    ("emirati arabi", "United Arab Emirates"),
    ("arabia saudita", "Saudi Arabia"),
    ("repubblica ceca", "Czech Republic"),
    ("sud africa", "South Africa"),
    ("sudafrica", "South Africa"),
    ("russia", "Russia"),
)

_COUNTRY_CODES = {
    "United States": "USA",
    "United Kingdom": "UK",
    "Japan": "JPN",
    "South Korea": "KOR",
    "Netherlands": "NLD",
    "China": "CHN",
    "Taiwan": "TWN",
    "Germany": "DEU",
    "France": "FRA",
    "Switzerland": "CHE",
    "Denmark": "DNK",
    "Canada": "CAN",
    "India": "IND",
    "Italy": "ITA",
    "Sweden": "SWE",
}

_MISSING = ("", "-", "nan", "none", "sconosciuto", "unknown")


def _strip_accents(text: str) -> str:
    for accented, plain in (
        ("à", "a'"),
        ("è", "e'"),
        ("é", "e'"),
        ("ì", "i'"),
        ("ò", "o'"),
        ("ù", "u'"),
    ):
        text = text.replace(accented, plain)
    return text


def canonical_country(value: object) -> str:
    """English canonical country name for an issuer-file value.

    Recognises English names and aliases, ISO-2 codes and Italian names;
    missing values give :data:`UNKNOWN`; anything else is returned stripped
    (so an unfamiliar country still aggregates under its own name).
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return UNKNOWN
    text = _strip_accents(str(value).strip())
    low = text.lower()
    if low in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[low]
    for prefix, canonical in _COUNTRY_PREFIXES:
        if low.startswith(prefix):
            return canonical
    if low in _MISSING:
        return UNKNOWN
    return text


def country_code(country: str) -> str:
    """ISO-3-style short code of a canonical country name (first three letters
    upper-cased when not listed), used to label charts."""
    return _COUNTRY_CODES.get(country, str(country)[:3].upper())


# ------------------------------------------------------------------- sectors
_SECTOR_ALIASES: dict[str, str] = {}


def _register_sector(canonical: str, *aliases: str) -> None:
    _SECTOR_ALIASES[canonical.lower()] = canonical
    for alias in aliases:
        _SECTOR_ALIASES[alias] = canonical


for _canonical, _aliases in (
    (
        "Information Technology",
        ("technology", "it", "tecnologia", "tecnologia dell'informazione", "informatica"),
    ),
    ("Financials", ("finance", "finanza", "finanziari", "servizi finanziari")),
    ("Health Care", ("healthcare", "sanita'", "sanita", "assistenza sanitaria")),
    (
        "Consumer Discretionary",
        ("beni voluttuari", "beni di consumo voluttuari"),
    ),
    (
        "Consumer Staples",
        (
            "beni di prima necessita'",
            "beni di consumo di prima necessita'",
        ),
    ),
    (
        "Communication Services",
        (
            "communication",
            "communications",
            "comunicazioni",
            "servizi di comunicazione",
            "telecomunicazioni",
        ),
    ),
    (
        "Industrials",
        ("industria", "prodotti industriali", "industriali", "industria (difesa)"),
    ),
    ("Materials", ("materiali", "materie prime")),
    ("Energy", ("energia",)),
    ("Utilities", ("servizi pubblici", "servizi di pubblica utilita'")),
    ("Real Estate", ("immobiliare",)),
):
    _register_sector(_canonical, *_aliases)

for _alias in ("sconosciuta", "sconosciuto", "other", "altro", "", "n.d."):
    _SECTOR_ALIASES[_alias] = UNKNOWN
_SECTOR_ALIASES["fondi (etf interni)"] = FUNDS_SECTOR
_SECTOR_ALIASES[FUNDS_SECTOR.lower()] = FUNDS_SECTOR


def canonical_sector(value: object) -> str:
    """GICS-style English sector name for an issuer-file value (English,
    Italian or already canonical); missing values give :data:`UNKNOWN`;
    anything else is returned stripped."""
    text = _strip_accents(str(value).strip())
    return _SECTOR_ALIASES.get(text.lower(), text if text else UNKNOWN)


# ----------------------------------------------------------------- companies
_COMPANY_SUFFIXES = frozenset(
    {
        "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD",
        "LIMITED", "PLC", "SA", "AG", "NV", "SE", "SPA", "AB", "ASA", "OYJ", "AS",
        "HOLDINGS", "HOLDING", "GROUP", "CLASS", "CL", "A", "B", "C", "H", "ORD",
        "REG", "SHS", "ADR", "GDR", "PREF", "PRF", "THE", "NPV", "DR", "UNITS",
        "KK", "KGAA", "SAB", "DE", "CV", "BHD", "TBK", "PCL", "N", "V", "S",
    }
)  # fmt: skip

#: Different companies that would be left with the same name: the legal form stays.
_DISTINCT = frozenset({"MERCK AND CO"})  # US; not Merck KGaA, Germany


def company_key(name: object) -> str:
    """Aggregation key of a company: the same issuer under different names or
    share classes collapses ("ALPHABET INC CLASS A" and "Alphabet Inc. C" →
    ``ALPHABET``). Trailing legal-form/class words are dropped, never the
    first word, and with them the "and" of "& Co"."""
    text = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("&", " AND "))
    words = [w for w in text.split() if w]
    while len(words) > 1 and words[-1] in _COMPANY_SUFFIXES:
        if " ".join(words) in _DISTINCT:
            break
        words.pop()
        if len(words) > 1 and words[-1] == "AND":
            words.pop()
    return " ".join(words)


# ------------------------------------------------------------ internal funds
# "FUND" is deliberately not matched: J-REITs such as "Nippon Building Fund"
# are companies, not ETFs.
_FUND_NAME = re.compile(r"\b(?:UCITS|ETF|SICAV)\b|^ISHARES\b", re.I)
_COUNTRY_IN_FUND_NAME = {
    "INDIA": "India",
    "BRAZIL": "Brazil",
    "CHINA": "China",
    "SAUDI": "Saudi Arabia",
    "TAIWAN": "Taiwan",
    "KOREA": "South Korea",
    "JAPAN": "Japan",
    "MEXICO": "Mexico",
    "SOUTH AFRICA": "South Africa",
    "INDONESIA": "Indonesia",
    "USA": "United States",
    "US ": "United States",
    "UK ": "United Kingdom",
    "EUROPE": "Europe (various)",
    "EMERGING": "Emerging (various)",
    "EM ": "Emerging (various)",
}


def reclassify_internal_funds(frame: pd.DataFrame) -> pd.DataFrame:
    """Funds held inside a fund (e.g. an iShares India ETF inside an EM
    fund) are not companies: they leave the company ranking and count under
    the country of the market they replicate, not the fund's domicile.

    Works on a frame with ``name``, ``country``, ``sector`` and ``residual``
    columns; flagged rows get ``residual=True``, sector :data:`FUNDS_SECTOR`
    and the name ``"(internal ETF: …)"``. Returns the input unchanged when
    no row looks like a fund.
    """
    is_fund = frame["name"].astype(str).str.contains(_FUND_NAME)
    if not is_fund.any():
        return frame
    out = frame.copy()
    for i in out.index[is_fund]:
        name = str(out.at[i, "name"]).upper() + " "
        out.at[i, "country"] = next(
            (v for k, v in _COUNTRY_IN_FUND_NAME.items() if k in name), UNKNOWN
        )
        out.at[i, "sector"] = FUNDS_SECTOR
        out.at[i, "residual"] = True
        out.at[i, "name"] = f"(internal ETF: {str(out.at[i, 'name']).title()[:40]})"
    return out
