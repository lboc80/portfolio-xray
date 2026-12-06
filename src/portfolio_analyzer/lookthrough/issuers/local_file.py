"""A holdings file the user put in the holdings folder.

It always wins over every other source: the user knows better than a
download. The file is found by ISIN, bare ticker or full ticker, in ``xlsx``,
``xls`` or ``csv``, in the exact case or lower case.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

from portfolio_analyzer.lookthrough.base import Fetched
from portfolio_analyzer.lookthrough.normalize import canonical_country
from portfolio_analyzer.lookthrough.parse import parse_holdings_table, read_raw_table

__all__ = ["check_countries", "find", "read"]

_EXTENSIONS = (".xlsx", ".xls", ".csv")


def find(directory: Path, ticker: str, isin: str) -> Path | None:
    """The manual file of the fund, or ``None``."""
    for stem in (isin, ticker.split(".")[0], ticker):
        for ext in _EXTENSIONS:
            for candidate in (stem + ext, stem.lower() + ext):
                path = directory / candidate
                if path.is_file():
                    return path
    return None


def check_countries(frame: pd.DataFrame, reject_countries: Sequence[str]) -> None:
    """Raise ``ValueError`` when ``frame`` holds a country in ``reject_countries``
    (the file is probably the wrong fund or index)."""
    banned = {canonical_country(c) for c in reject_countries}
    found = sorted(banned & set(frame["country"]))
    if found:
        raise ValueError(f"the file includes {', '.join(found)}: check the fund/index")


def read(path: Path, reject_countries: Sequence[str] = ()) -> Fetched:
    """Parse ``path``; ``as_of`` is the file's modification date.

    Raises ``ValueError`` when the table cannot be parsed or contains a
    country in ``reject_countries`` (a sign of the wrong fund or index).
    """
    table = parse_holdings_table(read_raw_table(path, path.name))
    check_countries(table.frame, reject_countries)
    as_of = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
    return Fetched(table, as_of)
