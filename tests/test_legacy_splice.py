"""``splice_config`` swaps a legacy script's PORTFOLIO_CONFIG region for another block."""

from __future__ import annotations

import pytest

from portfolio_analyzer.testing.legacy_runner import splice_config
from tests.tools.legacy_synthetic_config import SYNTHETIC_PORTFOLIO_CONFIG

TOP = "# ╔" + "═" * 10
SCRIPT = (
    "import os\n"
    "\n"
    f"{TOP}\n# ║  PORTFOLIO_CONFIG\n\n"
    "# --- 1. ISIN -> ticker ---\n"
    'ISIN_TO_YF = {"REAL": "REAL.MI"}\n'
    "TOTAL = 1\n"
    "\n"
    f"{TOP}\n# ║  FINE PORTFOLIO_CONFIG\n\n"
    "ENGINE = 2\n"
)


def test_splice_replaces_only_the_config_region() -> None:
    out = splice_config(SCRIPT, 'ISIN_TO_YF = {"FAKE": "FAKE.DE"}\n')
    assert "REAL" not in out and "TOTAL" not in out
    assert 'ISIN_TO_YF = {"FAKE": "FAKE.DE"}' in out
    assert out.startswith("import os\n") and out.endswith("ENGINE = 2\n")
    assert "FINE PORTFOLIO_CONFIG" in out
    compile(out, "<spliced>", "exec")


def test_splice_fails_loudly_without_the_region() -> None:
    with pytest.raises(ValueError):
        splice_config("x = 1\n", "y = 2\n")


def test_synthetic_block_is_valid_python_and_names_the_new_v4_10_settings() -> None:
    namespace: dict[str, object] = {}
    exec("from datetime import date\n" + SYNTHETIC_PORTFOLIO_CONFIG, namespace)
    assert namespace["EF_NUCLEO"] == ["EUNL.DE", "SXR8.DE"]
    assert namespace["ALIQUOTE_FISCALI"] == {"XEON.DE": 0.142}
    assert [x["nome"] for x in namespace["EF_SCENARI"]] == [  # type: ignore[attr-defined]
        "New money 10k -> world + EM",
        "Missing ticker (skipped)",
    ]
