"""Freeze the clock of a module that does ``from datetime import date, datetime``.

The legacy script reads ``date.today()`` and ``datetime.now()`` through names
imported into its own namespace, so patching ``datetime.date`` globally would
not reach it. :func:`freeze_clock` swaps those two names in the target module
for subclasses whose ``today``/``now`` return the frozen instant; every other
behaviour (arithmetic, comparisons, ``isinstance``) is inherited unchanged.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, tzinfo
from types import ModuleType
from unittest import mock

__all__ = ["freeze_clock", "frozen_types", "no_sleep"]


def frozen_types(as_of: date, at: datetime | None = None) -> tuple[type[date], type[datetime]]:
    """Return ``(FrozenDate, FrozenDateTime)`` classes pinned to ``as_of``."""
    instant = at or datetime(as_of.year, as_of.month, as_of.day, 12, 0, 0)

    class FrozenDate(date):
        @classmethod
        def today(cls) -> FrozenDate:
            return cls(as_of.year, as_of.month, as_of.day)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> FrozenDateTime:
            base = cls(
                instant.year,
                instant.month,
                instant.day,
                instant.hour,
                instant.minute,
                instant.second,
            )
            return base if tz is None else base.replace(tzinfo=tz)

        @classmethod
        def today(cls) -> FrozenDateTime:
            return cls.now()

    return FrozenDate, FrozenDateTime


@contextmanager
def freeze_clock(module: ModuleType, as_of: date, at: datetime | None = None) -> Iterator[None]:
    """Freeze ``module.date.today()`` and ``module.datetime.now()`` to ``as_of``."""
    frozen_date, frozen_datetime = frozen_types(as_of, at)
    with ExitStack() as stack:
        if hasattr(module, "date"):
            stack.enter_context(mock.patch.object(module, "date", frozen_date))
        if hasattr(module, "datetime"):
            stack.enter_context(mock.patch.object(module, "datetime", frozen_datetime))
        yield


@contextmanager
def no_sleep() -> Iterator[None]:
    """Turn ``time.sleep`` into a no-op (retry ladders run instantly)."""
    with mock.patch.object(time, "sleep", lambda _s: None):
        yield
