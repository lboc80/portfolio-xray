"""The error raised when a portfolio file cannot be read.

Reading a file gives a :class:`~portfolio_xray.portfolio.Portfolio` of
*unclassified* positions: the reader knows the file layout and nothing else
(no configuration, no instrument types, no network).
"""

from __future__ import annotations

__all__ = ["ExportParseError"]


class ExportParseError(ValueError):
    """The portfolio file could not be read."""
