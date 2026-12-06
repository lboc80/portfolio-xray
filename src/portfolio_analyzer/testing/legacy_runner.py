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

__all__ = ["legacy_session", "load_legacy"]


def load_legacy(path: Path, holdings_dir: Path) -> ModuleType:
    """Import the legacy script as a module and point its holdings cache at
    ``holdings_dir`` (a fresh temporary directory, so no cache is reused)."""
    spec = importlib.util.spec_from_file_location("legacy_suite", path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["legacy_suite"] = module
    spec.loader.exec_module(module)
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
