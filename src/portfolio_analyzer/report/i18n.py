"""Report text in the user's language.

Every label the report shows lives in ``locales/<language>.yaml`` under a
dotted key (``section.title``); the code asks for the key, never writes the
words. English is the default and the fallback: a key missing from another
language is shown in English, a key missing from English is a programming
error (:class:`MissingTranslationError`).

Country and sector names are data, not labels: the engine aggregates on the
canonical English names, and :meth:`Translator.country` / ``sector`` only
translate them for display (an unknown name is shown as it is).
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from typing import Any

import yaml

from portfolio_analyzer.config.models import ReportConfig
from portfolio_analyzer.diagnostics import Diagnostic

__all__ = ["DEFAULT_LANGUAGE", "MissingTranslationError", "Translator", "translator_for"]

DEFAULT_LANGUAGE = "en"
_NAME_TABLES = ("countries", "sectors")


class MissingTranslationError(KeyError):
    """A key that the English locale does not define."""


class Translator:
    """Looks up labels for one language."""

    def __init__(self, language: str = DEFAULT_LANGUAGE) -> None:
        self.language = language
        self._english = _load(DEFAULT_LANGUAGE)
        self._labels = self._english if language == DEFAULT_LANGUAGE else _load(language)

    def __call__(self, key: str, /, **params: object) -> str:
        """The label for ``key`` with ``{name}`` placeholders filled from ``params``."""
        text = self._labels.get(key)
        if text is None:
            text = self._english.get(key)
        if text is None:
            raise MissingTranslationError(key)
        return text.format(**params) if params else text

    def diagnostic(self, item: Diagnostic) -> str:
        """``item`` in this language.

        The template is ``diagnostics.<code>`` in the locale, filled from the
        diagnostic's context (lists are joined with commas). A code without a
        template, or a context that lacks a value, falls back to the English
        message.
        """
        params = {
            k: ", ".join(map(str, v)) if isinstance(v, list | tuple) else v
            for k, v in item.context.items()
        }
        try:
            text = self(f"diagnostics.{item.code}", **params)
        except (MissingTranslationError, KeyError, IndexError, ValueError):
            return item.message
        # Without parameters the template comes back untouched.
        return item.message if "{" in text else text

    def country(self, name: str) -> str:
        """``name`` (canonical English) in this language."""
        return self._name("countries", name)

    def sector(self, name: str) -> str:
        """``name`` (canonical English) in this language."""
        return self._name("sectors", name)

    def _name(self, table: str, name: str) -> str:
        return _names(self.language).get(table, {}).get(name, name)


def translator_for(config: ReportConfig) -> Translator:
    """The translator for ``config.language``."""
    return Translator(config.language)


@cache
def _locale(language: str) -> dict[str, Any]:
    path = resources.files("portfolio_analyzer.report") / "locales" / f"{language}.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"no locale for language {language!r}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"locale {language}: the top level must be a mapping")
    return data


def _load(language: str) -> dict[str, str]:
    """The labels of ``language`` as ``dotted.key -> text`` (name tables apart)."""
    flat: dict[str, str] = {}

    def walk(prefix: str, node: dict[str, Any]) -> None:
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                walk(path, value)
            else:
                flat[path] = str(value)

    walk("", {k: v for k, v in _locale(language).items() if k not in _NAME_TABLES})
    return flat


@cache
def _names(language: str) -> dict[str, dict[str, str]]:
    data = _locale(language)
    return {t: {str(k): str(v) for k, v in data.get(t, {}).items()} for t in _NAME_TABLES}
