"""Small JSON files that remember answers between runs.

A cache is only a shortcut, so problems never stop a run: an unreadable or
damaged file reads as empty, and a failed write is silent.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

__all__ = ["read_entries", "write_entries"]


def read_entries(path: Path) -> dict[str, dict[str, object]]:
    """The entries stored in ``path``, keyed as written."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(v, dict)}


def write_entries(path: Path, entries: dict[str, dict[str, object]]) -> None:
    """Replace the file at ``path`` in one step, so it is never half written."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(dict(sorted(entries.items())), fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    except OSError:
        pass
