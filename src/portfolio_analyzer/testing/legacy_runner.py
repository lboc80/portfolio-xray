"""Run the scrubbed legacy script under the fakes and a frozen clock.

Used by ``tests/tools/make_reference.py`` and by the regression tests while
``legacy/`` still exists. Nothing here is part of the public API.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from portfolio_analyzer.testing.clock import freeze_clock, no_sleep
from portfolio_analyzer.testing.fakes import activate
from portfolio_analyzer.testing.scenario import ReferenceScenario

__all__ = ["config_region", "legacy_session", "load_legacy", "splice_config"]


CONFIG_START = "# --- 1. ISIN"
CONFIG_END_MARKER = "FINE PORTFOLIO_CONFIG"
BANNER_TOP = "# \u2554"


def _config_bounds(lines: list[str]) -> tuple[int, int]:
    """Line indices ``(start, end)`` of the ``PORTFOLIO_CONFIG`` region: from the
    ``# --- 1. ISIN`` comment to the banner that announces ``FINE PORTFOLIO_CONFIG``."""
    start = next((i for i, line in enumerate(lines) if line.startswith(CONFIG_START)), None)
    marker = next((i for i, line in enumerate(lines) if CONFIG_END_MARKER in line), None)
    if start is None or marker is None or marker <= start:
        raise ValueError("PORTFOLIO_CONFIG region not found in the legacy script")
    end = marker
    while end > start and not lines[end].startswith(BANNER_TOP):
        end -= 1
    return start, end


def config_region(source: str) -> str:
    """The ``PORTFOLIO_CONFIG`` region of a legacy script, as text."""
    lines = source.splitlines(keepends=True)
    start, end = _config_bounds(lines)
    return "".join(lines[start:end])


def splice_config(source: str, config_block: str) -> str:
    """Replace the ``PORTFOLIO_CONFIG`` region of a legacy script with ``config_block``."""
    lines = source.splitlines(keepends=True)
    start, end = _config_bounds(lines)
    return "".join(lines[:start]) + config_block.rstrip("\n") + "\n\n\n" + "".join(lines[end:])


def load_legacy(path: Path, holdings_dir: Path, *, config_block: str | None = None) -> ModuleType:
    """Import the legacy script as a module and point its holdings cache at
    ``holdings_dir`` (a fresh temporary directory, so no cache is reused).

    With ``config_block`` the script's own ``PORTFOLIO_CONFIG`` region is
    replaced in memory by that block (see ``splice_config``): this is how a
    script that holds a real portfolio is run on the synthetic one."""
    if config_block is None:
        spec = importlib.util.spec_from_file_location("legacy_suite", path)
        if spec is None or spec.loader is None:
            raise ImportError(str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules["legacy_suite"] = module
        spec.loader.exec_module(module)
    else:
        source = splice_config(path.read_text(encoding="utf-8"), config_block)
        module = ModuleType("legacy_suite")
        module.__file__ = str(path)
        sys.modules["legacy_suite"] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
    module.MODEL_CONFIG["holdings_dir"] = str(holdings_dir)
    return module


@contextmanager
def legacy_session(
    module: ModuleType, scenario: ReferenceScenario, workdir: Path
) -> Iterator[io.StringIO]:
    """Fakes active, clock frozen, sleeps disabled, cwd in ``workdir`` and
    stdout captured into the yielded buffer (the legacy prints everything)."""
    buffer = io.StringIO()
    previous = Path.cwd()
    os.chdir(workdir)
    try:
        with (
            activate(scenario.yahoo, scenario.http),
            freeze_clock(module, scenario.as_of),
            no_sleep(),
            contextlib.redirect_stdout(buffer),
        ):
            yield buffer
    finally:
        os.chdir(previous)
