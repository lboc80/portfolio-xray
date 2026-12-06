"""Deserialisers for the pandas objects embedded in ``tests/fixtures/reference.json``.

``tests/tools/make_reference.py`` serialises every ``pandas.Series`` as
``{"index": [...], "values": [...]}`` and every ``pandas.DataFrame`` as
``{"index": [...], "columns": [...], "data": [[...], ...]}`` (see
``to_jsonable`` there). These helpers reverse that for regression tests.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = ["to_frame", "to_matrix", "to_series"]


def to_series(payload: dict[str, Any]) -> pd.Series:
    """A serialised ``pandas.Series`` with a plain (non-date) index."""
    return pd.Series(payload["values"], index=payload["index"], dtype=float)


def to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """A serialised ``pandas.DataFrame`` whose index is a date (a price panel,
    a drawdown table indexed by date, ...)."""
    return pd.DataFrame(
        payload["data"], index=pd.to_datetime(payload["index"]), columns=payload["columns"]
    ).astype(float)


def to_matrix(payload: dict[str, Any]) -> pd.DataFrame:
    """A serialised ``pandas.DataFrame`` whose index is not a date (a
    covariance or correlation matrix, a per-asset table indexed by ticker)."""
    return pd.DataFrame(payload["data"], index=payload["index"], columns=payload["columns"]).astype(
        float
    )
