"""Sanity checks on the synthetic example files shipped in ``examples/``."""

from __future__ import annotations

import csv
from pathlib import Path


def test_example_portfolio_has_directa_layout(examples_dir: Path) -> None:
    text = (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines(), delimiter=";"))
    header_idx = next(i for i, r in enumerate(rows) if r and r[0] == "Strumento")
    header = rows[header_idx]
    assert header[:3] == ["Strumento", "Ticker", "Isin"]
    assert "Quantita" in header and "Valore attuale" in header and "Prezzo medio" in header
    positions = [r for r in rows[header_idx + 1 :] if r and r[0].strip()]
    assert len(positions) == 9
    assert any(r[0].startswith("Valore portafoglio") for r in rows[:header_idx])
    assert any(r[0].startswith("Data estrazione") for r in rows[:header_idx])
