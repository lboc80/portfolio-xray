"""Warnings as data.

The legacy script printed ``[!]`` and ``[i]`` lines inline. The port collects
them as :class:`Diagnostic` records attached to results, so the report can
render them and tests can assert on their codes rather than on wording.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

__all__ = ["Diagnostic", "Diagnostics", "Severity"]

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class Diagnostic:
    code: str
    """Stable machine-readable identifier (``snake_case``)."""
    message: str
    """Human-readable English text; the report may translate it."""
    severity: Severity = "warning"
    context: dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        tag = {"info": "[i]", "warning": "[!]", "error": "[x]"}[self.severity]
        return f"{tag} {self.message}"


class Diagnostics(list[Diagnostic]):
    """A list of diagnostics with convenience constructors."""

    def add(
        self, code: str, message: str, severity: Severity = "warning", **context: object
    ) -> Diagnostic:
        item = Diagnostic(code=code, message=message, severity=severity, context=context)
        self.append(item)
        return item

    def info(self, code: str, message: str, **context: object) -> Diagnostic:
        return self.add(code, message, "info", **context)

    def warn(self, code: str, message: str, **context: object) -> Diagnostic:
        return self.add(code, message, "warning", **context)

    def codes(self) -> list[str]:
        return [d.code for d in self]

    def has(self, code: str) -> bool:
        return any(d.code == code for d in self)
