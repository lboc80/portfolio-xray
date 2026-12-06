"""ECB EUR/USD reference rate (legacy ``_CAMBIO_BCE`` / ``_cambio_eurusd_bce``).

Daily USD-per-EUR fixings since 1999 from the ECB data API (CSV export). The
daily series is memoised, failure included, so the API is asked once per run;
``fetch`` cuts and resamples it like every other price source.
"""

from __future__ import annotations

import io

import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import Interval, Period, PriceSeries
from portfolio_analyzer.prices.http import http_get
from portfolio_analyzer.prices.resample import cut_and_resample

__all__ = ["ECB_URL", "EURUSD", "EcbFxProvider"]

ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?format=csvdata"
#: The only symbol this provider serves (Yahoo spells it ``EURUSD=X``).
EURUSD = "EURUSD"
MIN_ROWS = 100


class EcbFxProvider:
    """EUR/USD reference rate as a :class:`PriceProvider` (quote in USD)."""

    name = "ecb"

    def __init__(self, diagnostics: Diagnostics | None = None) -> None:
        self.diagnostics = diagnostics if diagnostics is not None else Diagnostics()
        self._loaded = False
        self._daily: pd.Series | None = None

    def daily(self) -> pd.Series | None:
        """The raw daily series (memoised; ``None`` when the download failed)."""
        if not self._loaded:
            self._daily = self._download()
            self._loaded = True
        return self._daily

    def _download(self) -> pd.Series | None:
        try:
            r = http_get(ECB_URL, timeout=60, extra_headers={"Accept": "text/csv"})
            df = pd.read_csv(io.StringIO(r.text))
            col_t = "TIME_PERIOD" if "TIME_PERIOD" in df else df.columns[-2]
            col_v = "OBS_VALUE" if "OBS_VALUE" in df else df.columns[-1]
            series = pd.Series(
                pd.to_numeric(df[col_v], errors="coerce").to_numpy(),
                index=pd.to_datetime(df[col_t]),
            )
            series = series.dropna().sort_index()
            if len(series) < MIN_ROWS:
                raise ValueError("series too short")
        except Exception as e:  # any failure means "use the fallback"
            error = str(e)[:60]
            self.diagnostics.warn(
                "ecb_unavailable", f"ECB EUR/USD rate unavailable ({error})", error=error
            )
            return None
        return series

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
