"""Importer interface.

An importer turns a broker export into a :class:`~portfolio_analyzer.portfolio.Portfolio`
of *unclassified* positions. It knows the file layout and nothing else: no
configuration, no instrument types, no network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from portfolio_analyzer.portfolio.schema import Portfolio

__all__ = ["ExportParseError", "Importer"]


class ExportParseError(ValueError):
    """The export could not be parsed."""


@runtime_checkable
class Importer(Protocol):
    name: str

    def sniff(self, text: str) -> bool:
        """Whether ``text`` looks like an export this importer understands."""
        ...

    def parse(self, text: str) -> Portfolio:
        """Parse the decoded export."""
        ...

    def load(self, path: str | Path) -> Portfolio:
        """Read and parse a file."""
        ...
