"""Bad-data filters applied to close-price series.

Two legacy heuristics, ported unchanged:

* :func:`remove_transient_spikes` (legacy ``pulisci_prezzi_anomali``): a jump
  beyond a threshold that reverts to the starting level within a few days is a
  data error (typical of young or thinly traded listings); the anomalous
  stretch is replaced by the last good price. Genuine moves, which do not
  revert, are left alone.
* :func:`fix_level_shifts_against_proxy` (legacy ``_correggi_salti_con_proxy``):
  a return that diverges from a long-history proxy *and* whose divergence is
  not reabsorbed within a centred window is a scale/currency error (typical of
  a new listing quoted in USD for a few weeks and then in EUR); the proxy
  return is used on those days.

Both are pure: they take series and return series, never download, and record
what they changed in a :class:`~portfolio_analyzer.diagnostics.Diagnostics`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.prices.base import Interval

__all__ = ["fix_level_shifts_against_proxy", "remove_transient_spikes"]


def remove_transient_spikes(
    series: pd.Series,
    label: str = "",
    threshold: float = 0.08,
    max_days: int = 5,
    tolerance: float = 0.03,
    diagnostics: Diagnostics | None = None,
) -> pd.Series:
    """Replace price spikes that revert within ``max_days`` by the last good price.

    A move of more than ``threshold`` (relative, versus the previous close)
    followed within ``max_days`` observations by a price within ``tolerance``
    of the pre-jump level is treated as bad data: every price from the jump up
    to (excluding) the reverting observation is set to the pre-jump level.

    The threshold is adaptive: with more than 20 finite log returns it is
    raised to ``6 * 1.4826 * MAD`` of the log returns when that is larger, so
    the genuinely extreme days of a volatile fund are not touched.

    Returns the input object itself when nothing is corrected (also for series
    shorter than 3 points); otherwise a new series with the same index and
    name, and an ``spikes_removed`` info diagnostic.
    """
    v = series.astype(float).to_numpy().copy()
    if len(v) < 3:
        return series
    r = np.diff(np.log(np.where(v > 0, v, np.nan)))
    r = r[np.isfinite(r)]
    if len(r) > 20:
        sigma = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        threshold = max(threshold, 6 * sigma)
    n, corrected, i = len(v), 0, 1
    while i < n:
        if v[i - 1] > 0 and abs(v[i] / v[i - 1] - 1) > threshold:
            base = v[i - 1]
            end: int | None = None
            for j in range(i + 1, min(n, i + 1 + max_days)):
                if abs(v[j] / base - 1) <= tolerance:
                    end = j
                    break
            if end is not None:
                v[i:end] = base
                corrected += end - i
                i = end
                continue
        i += 1
    if corrected:
        if diagnostics is not None:
            diagnostics.info(
                "spikes_removed",
                f"{label}: {corrected} anomalous prices corrected "
                f"(jumps > {threshold:.0%} reverting within {max_days} days)",
                label=label,
                count=corrected,
                threshold=threshold,
                max_days=max_days,
            )
        return pd.Series(v, index=series.index, name=series.name)
    return series


def fix_level_shifts_against_proxy(
    direct_returns: pd.Series,
    proxy_returns: pd.Series,
    label: str,
    interval: Interval,
    diagnostics: Diagnostics | None = None,
) -> pd.Series:
    """Replace direct returns that diverge persistently from the proxy.

    The direct returns are compared with the proxy returns of the same day
    (daily data, keys = normalised dates) or of the same month (weekly and
    monthly data, keys = month periods; only checked when there are at most 12
    comparable observations, i.e. a young listing). European exchanges close
    before Wall Street, so a single day's differential can be large and cancel
    the next day: a return is suspect only when its own differential *and* the
    sum of the differentials over a centred window (5 days / 3 months) both
    exceed the threshold with the same sign. Suspect returns are replaced by
    the proxy return.

    The threshold is 0.10, raised to ``8 * 1.4826 * MAD`` of the differentials
    when there are more than 40 of them.

    Returns the input object itself when nothing is repaired; otherwise a new
    series on the original index and a ``level_shifts_repaired`` info
    diagnostic with the count and the first three dates with their
    differentials.
    """
    if len(direct_returns) == 0 or len(proxy_returns) == 0:
        return direct_returns
    rp = proxy_returns.copy()
    rp.index = pd.to_datetime(rp.index)
    rd = direct_returns.copy()
    rd.index = pd.to_datetime(rd.index)
    rd_index = pd.DatetimeIndex(rd.index)
    rp_index = pd.DatetimeIndex(rp.index)
    key_d: pd.Index
    key_p: pd.Index
    if interval == "1d":
        key_d, key_p = rd_index.normalize(), rp_index.normalize()
    else:
        key_d, key_p = rd_index.to_period("M"), rp_index.to_period("M")
    rp_aligned = pd.Series(rp.to_numpy(), index=key_p).groupby(level=0).last()
    comparison = pd.Series(rp_aligned.reindex(key_d).to_numpy(), index=rd.index)
    diff = (rd - comparison).dropna()
    if len(diff) == 0:
        return direct_returns
    if interval != "1d":
        if len(diff) > 12:
            return direct_returns  # monthly data: only young listings are checked
        base, window = 0.10, 3
    else:
        base, window = 0.10, 5
    threshold = base
    if len(diff) > 40:
        sigma = 1.4826 * float(np.median(np.abs(diff - np.median(diff))))
        threshold = max(base, 8 * sigma)
    persistent = diff.rolling(window, center=True, min_periods=1).sum()
    suspects = diff.index[
        (diff.abs() > threshold)
        & (persistent.abs() > threshold)
        & (np.sign(diff) == np.sign(persistent))
    ]
    if len(suspects) == 0:
        return direct_returns
    rd.loc[suspects] = comparison.loc[suspects]
    if diagnostics is not None:
        first = [(pd.Timestamp(d).date(), float(diff[d])) for d in suspects[:3]]
        unit = "daily" if interval == "1d" else "monthly"
        examples = ", ".join(f"{d} {x:+.0%}" for d, x in first)
        diagnostics.info(
            "level_shifts_repaired",
            f"{label}: {len(suspects)} {unit} returns inconsistent with the proxy "
            f"repaired (level shift not reabsorbed, e.g. a currency change in the "
            f"data: {examples})",
            label=label,
            count=len(suspects),
            interval=interval,
            threshold=threshold,
            first_dates=[d.isoformat() for d, _ in first],
            first_differentials=[x for _, x in first],
        )
    rd.index = direct_returns.index
    return rd
