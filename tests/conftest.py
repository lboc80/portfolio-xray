"""Shared pytest configuration.

Network access is disabled for the whole suite via ``--disable-socket`` in
``pyproject.toml``; every external source is replaced by the fakes in
``portfolio_analyzer.testing``.
"""

# ruff: noqa: E402
from __future__ import annotations

import sys

# Never write __pycache__ during test runs, whatever launched pytest (shell,
# VS Code test discovery, CI). Must run before any other import so that
# everything imported below is covered too.
sys.dont_write_bytecode = True

from pathlib import Path

import pytest

# Imported at collection time, before pytest-socket blocks sockets: importing
# yfinance pulls in curl_cffi/asyncio, which touch the socket module.
import yfinance
import yfinance.shared  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_request_spacing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fakes answer instantly; spacing requests to one host would only
    make the suite sleep."""
    from portfolio_analyzer.prices.http import THROTTLE

    monkeypatch.setattr(THROTTLE, "min_interval", 0.0)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def examples_dir() -> Path:
    return ROOT / "examples"


@pytest.fixture(scope="session")
def reference(fixtures_dir: Path) -> dict[str, object]:
    """The legacy reference numbers (``tests/fixtures/reference.json``)."""
    import json

    with (fixtures_dir / "reference.json").open(encoding="utf-8") as fh:
        data: dict[str, object] = json.load(fh)
    return data


@pytest.fixture(scope="session")
def example_config(examples_dir: Path):  # type: ignore[no-untyped-def]
    """The example configuration (matches the legacy config of the fixture)."""
    from portfolio_analyzer.config import load_config

    return load_config(examples_dir / "config.example.yaml").config


def rekey_by_ticker(config, mapping):  # type: ignore[no-untyped-def]
    """Re-key an ISIN-keyed mapping by the legacy ticker labels used in
    ``reference.json``; keys that are not ISINs are kept."""
    return {config.ticker_of(k) or k: v for k, v in mapping.items()}


@pytest.fixture(scope="session")
def by_ticker(example_config):  # type: ignore[no-untyped-def]
    def _rekey(mapping):  # type: ignore[no-untyped-def]
        return rekey_by_ticker(example_config, mapping)

    return _rekey
