"""ECB EUR/USD reference rate.

Daily USD-per-EUR fixings since 1999 from the ECB data API (CSV export). The
daily series is memoised, failure included, so the API is asked once per run;
``fetch`` cuts and resamples it like every other price source.

The export is large and the API slow (seconds to tens of seconds), so
:meth:`EcbFxProvider.start` can begin the download on a background thread
while the run fetches the other prices, and a ``cache_file`` keeps the series
on disk for ``cache_hours``: a later run within that time asks nothing.
"""

from __future__ import annotations

import io
import os
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd

from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.prices.base import Interval, Period, PriceSeries
from portfolio_xray.prices.http import http_get
from portfolio_xray.prices.resample import cut_and_resample

__all__ = ["ECB_URL", "EURUSD", "EcbFxProvider"]

ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?format=csvdata"
#: The only symbol this provider serves (Yahoo spells it ``EURUSD=X``).
EURUSD = "EURUSD"
MIN_ROWS = 100
#: How long a cached series is used before the ECB is asked again.
CACHE_HOURS = 12.0


class EcbFxProvider:
    """EUR/USD reference rate as a :class:`PriceProvider` (quote in USD)."""

    name = "ecb"

    def __init__(
        self,
        diagnostics: Diagnostics | None = None,
        cache_file: Path | None = None,
        cache_hours: float = CACHE_HOURS,
    ) -> None:
        self.diagnostics = diagnostics if diagnostics is not None else Diagnostics()
        self.cache_file = cache_file
        self.cache_hours = cache_hours
        self._loaded = False
        self._daily: pd.Series | None = None
        self._error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Begin loading the series on a background thread; :meth:`daily`
        waits for it. Calling it again, or after the load, does nothing."""
        if self._loaded or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._load, name="ecb-eurusd", daemon=True)
        self._thread.start()

    def daily(self) -> pd.Series | None:
        """The raw daily series (memoised; ``None`` when the download failed)."""
        if not self._loaded:
            if self._thread is not None:
                self._thread.join()
            else:
                self._load()
            self._loaded = True
            # the warning is emitted here, on the caller's thread, so the
            # diagnostics keep the order of a run without the background load
            if self._error is not None:
                self.diagnostics.warn(
                    "ecb_unavailable",
                    f"ECB EUR/USD rate unavailable ({self._error})",
                    error=self._error,
                )
        return self._daily

    def _load(self) -> None:
        cached = self._read_cache()
        if cached is not None:
            self._daily = cached
            return
        try:
            self._daily = self._download()
        except Exception as e:  # any failure means "use the fallback"
            self._error = str(e)[:60]
            return
        self._write_cache(self._daily)

    def _download(self) -> pd.Series:
        r = http_get(ECB_URL, timeout=60, extra_headers={"Accept": "text/csv"})
        df = pd.read_csv(io.StringIO(r.text))
        col_t = "TIME_PERIOD" if "TIME_PERIOD" in df else df.columns[-2]
        col_v = "OBS_VALUE" if "OBS_VALUE" in df else df.columns[-1]
        return _checked(
            pd.Series(
                pd.to_numeric(df[col_v], errors="coerce").to_numpy(),
                index=pd.to_datetime(df[col_t]),
            )
        )

    def _read_cache(self) -> pd.Series | None:
        """The cached series, or ``None`` when there is none, it is older than
        ``cache_hours`` or it cannot be read."""
        path = self.cache_file
        if path is None or not path.is_file():
            return None
        if time.time() - path.stat().st_mtime > self.cache_hours * 3600:
            return None
        try:
            df = pd.read_csv(path)
            return _checked(pd.Series(df["value"].to_numpy(), index=pd.to_datetime(df["date"])))
        except Exception:  # a damaged cache is a miss
            return None

    def _write_cache(self, series: pd.Series) -> None:
        path = self.cache_file
        if path is None:
            return
        days = pd.DatetimeIndex(series.index).strftime("%Y-%m-%d")
        frame = pd.DataFrame({"date": days, "value": series.to_numpy()})
        partial: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # a file of its own, renamed into place: two runs never mix their writes
            fd, partial = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".partial")
            with os.fdopen(fd, "w", newline="") as out:
                frame.to_csv(out, index=False)
            os.replace(partial, path)
        except OSError:  # an unwritable cache only costs the next run a download
            if partial is not None:
                Path(partial).unlink(missing_ok=True)

    def fetch(
        self, symbol: str = EURUSD, period: Period = "max", interval: Interval = "1d"
    ) -> PriceSeries | None:
        """The rate cut to ``period`` and resampled to ``interval``; ``None``
        for any symbol other than EUR/USD or when the ECB is unavailable."""
        if symbol not in (EURUSD, "EURUSD=X"):
            return None
        out = cut_and_resample(self.daily(), period, interval)
        if out is None:
            return None
        return PriceSeries(out, symbol=symbol, source=self.name, currency="USD")


def _checked(series: pd.Series) -> pd.Series:
    """``series`` without gaps, in date order; ``ValueError`` when too short."""
    series = series.astype(float).dropna().sort_index().rename_axis(None)
    if len(series) < MIN_ROWS:
        raise ValueError("series too short")
    return series
