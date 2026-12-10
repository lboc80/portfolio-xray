"""Guard against personal data leaking into tracked files.

The forbidden values themselves must not appear in the repository, so the
checks are structural: broker account lines must carry the synthetic account,
and no file may reference a personal Google Drive folder.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ACCOUNT_LINE = re.compile(r"^Conto : (.+)$", re.M)
SYNTHETIC_ACCOUNT = "X00000 Example Holder"
FORBIDDEN = [
    re.compile(r"MyDrive/(?!portfolio-analyzer)"),
    re.compile(r"\bM\d{4}\b(?!\.\d)"),  # broker account pattern (not a bond code)
]
TEXT_SUFFIXES = {".py", ".csv", ".md", ".yaml", ".yml", ".toml", ".json", ".txt", ".ipynb"}


def _tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    return [root / line for line in out.splitlines() if Path(line).suffix in TEXT_SUFFIXES]


def test_tracked_text_files_contain_no_personal_markers(repo_root: Path) -> None:
    offenders: list[str] = []
    for path in _tracked_files(repo_root):
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        for m in ACCOUNT_LINE.finditer(text):
            if m.group(1).strip("; \r") != SYNTHETIC_ACCOUNT:
                offenders.append(f"{path}: account line")
        if path.name == "test_no_personal_data.py":
            continue
        for pat in FORBIDDEN:
            if pat.search(text):
                offenders.append(f"{path}: {pat.pattern}")
    assert not offenders, "\n".join(offenders)


# --------------------------------------------------- the fixture stays synthetic
ISIN = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b")
LISTED_TICKER = re.compile(r"\b[A-Z0-9]{2,6}\.(?:MI|DE|L|PA|AS)\b")
SYNTHETIC_UNIVERSE = (
    "examples/example_portfolio.csv",
    "examples/config.example.yaml",
    "src/portfolio_analyzer/testing/universe.py",
    "src/portfolio_analyzer/testing/holdings_universe.py",
)


def _synthetic_text(root: Path) -> str:
    return "\n".join((root / name).read_text(encoding="utf-8") for name in SYNTHETIC_UNIVERSE)


def _identifiers(text: str) -> set[str]:
    return set(ISIN.findall(text)) | set(LISTED_TICKER.findall(text))


def test_reference_fixture_only_names_the_synthetic_universe(repo_root: Path) -> None:
    """Every ISIN and exchange-suffixed ticker in ``reference.json`` is one of
    the synthetic universe's (the example CSV, the example config, the fakes)."""
    fixture = (repo_root / "tests" / "fixtures" / "reference.json").read_text(encoding="utf-8")
    allowed = _identifiers(_synthetic_text(repo_root))
    assert allowed, "synthetic universe not found"
    stray = sorted(_identifiers(fixture) - allowed)
    assert not stray, f"{len(stray)} identifier(s) in reference.json are not synthetic: {stray}"
