"""End-to-end run of the scrubbed legacy script under the reference scenario.

Slow (~1 minute: the legacy builds the whole PDF). It guards the safety net:
if the fakes stop satisfying the legacy, the reference fixture cannot be
trusted. Skipped when ``legacy/`` (local only, never committed) is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.tools.make_reference import LEGACY, check_output, run_legacy_main

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not LEGACY.exists(), reason="legacy/ is local only, not in the repo"),
]


def test_legacy_runs_all_sections_under_the_fakes(tmp_path: Path) -> None:
    text, pdf = run_legacy_main(tmp_path)
    assert check_output(text) == []
    assert Path(pdf).exists() and Path(pdf).stat().st_size > 100_000
    # the deliberate failure modes of the scenario were all exercised
    for marker in (
        "justETF IE00B4L5Y983: HTTP 500",
        "EUNL.DE senza dati su Yahoo: uso SWDA.MI",
        "Cambio EUR/USD dalla BCE",
        "QDVE.DE: 3 prezzi anomali di Yahoo corretti",
        "QDVE.DE: 1 rendimenti giornalieri incoerenti col proxy corretti",
        "QDVE.DE: Yahoo (QDVE.DE) 35.5200 vs CSV 29.6000 (>15%), uso CSV",
        "Storia estesa/proxy: IUSN.DE<-SCZ, QDVE.DE<-XLK",
        "[proxy:IOO]",
        "SPDR MSCI EM (SPYM)",
        "QDVE top 10 (illustrativo)",
        "Dati per titolo incompleti per QDVE",
        "Sovrapposizioni tra ETF: 8 coppie",
        "SEZIONE CONCLUSIVA AUTOMATICA",
    ):
        assert marker in text, marker
