"""Sanity checks on the synthetic example files shipped in ``examples/``."""

from __future__ import annotations

from pathlib import Path

from portfolio_xray.importers.standard import FIELDS


def test_example_portfolio_has_the_standard_layout(examples_dir: Path) -> None:
    lines = (examples_dir / "example_portfolio.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "Example portfolio"
    assert lines[1] == "2025-06-30T12:00:00Z"
    assert lines[2].split(";") == list(FIELDS)
    rows = [line.split(";") for line in lines[3:]]
    assert len(rows) == 10 and rows[-1][0] == "CASH"  # nine positions and the cash
    assert all(len(r) == len(FIELDS) for r in rows)
