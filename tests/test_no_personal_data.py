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
