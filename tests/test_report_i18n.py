"""Report locales and the translator."""

from __future__ import annotations

import re
import string
from pathlib import Path

import pytest
import yaml

from portfolio_analyzer.config.models import ReportConfig
from portfolio_analyzer.lookthrough import normalize
from portfolio_analyzer.report import i18n
from portfolio_analyzer.report.i18n import MissingTranslationError, Translator, translator_for

LOCALES = Path(i18n.__file__).parent / "locales"


def labels(language: str) -> dict[str, str]:
    return i18n._load(language)


def placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_the_default_language_is_english() -> None:
    assert Translator().language == "en"
    assert translator_for(ReportConfig())("disclaimer").startswith("This is not financial advice")


def test_italian_labels_and_english_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    it = Translator("it")
    assert it("disclaimer").startswith("Questa non è una consulenza")
    # a key that only English has is shown in English
    monkeypatch.setitem(it._english, "only.english", "Only English")
    assert it("only.english") == "Only English"
    with pytest.raises(MissingTranslationError):
        it("no.such.key")


def test_placeholders_are_filled(monkeypatch: pytest.MonkeyPatch) -> None:
    t = Translator()
    monkeypatch.setitem(t._english, "greeting", "{n} funds, {name}")
    assert t("greeting", n=3, name="x") == "3 funds, x"


def test_unknown_language_is_an_error() -> None:
    with pytest.raises(ValueError, match="no locale"):
        Translator("xx")


def test_names_are_translated_and_unknown_ones_kept() -> None:
    it, en = Translator("it"), Translator("en")
    assert it.country("United States") == "Stati Uniti"
    assert it.sector("Health Care") == "Sanità"
    assert it.country("Atlantis") == "Atlantis"
    assert en.country("United States") == "United States"


def test_every_canonical_country_and_sector_has_an_italian_label() -> None:
    countries = set(normalize._COUNTRY_ALIASES.values()) | {normalize.UNKNOWN}
    sectors = set(normalize._SECTOR_ALIASES.values())
    assert [c for c in countries if c not in i18n._names("it")["countries"]] == []
    assert [s for s in sectors if s not in i18n._names("it")["sectors"]] == []


def test_locales_define_the_same_keys_and_placeholders() -> None:
    english = labels("en")
    for path in LOCALES.glob("*.yaml"):
        language = path.stem
        other = labels(language)
        assert set(other) <= set(english), f"{language} has keys English lacks"
        assert set(english) <= set(other), f"{language} lacks keys English has"
        for key, text in other.items():
            assert placeholders(text) == placeholders(english[key]), f"{language}:{key}"


def test_locale_files_are_clean_yaml() -> None:
    for path in LOCALES.glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        assert "\t" not in text
        assert isinstance(yaml.safe_load(text), dict)
        assert not re.search(r"[ \t]+$", text, re.M), f"{path.name}: trailing spaces"
