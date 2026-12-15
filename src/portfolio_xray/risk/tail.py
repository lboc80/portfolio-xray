"""Historic and parametric tail risk (legacy ``_cvar_historic``,
``_cvar_parametric``).

``scipy`` is always available in this environment, so the legacy's
try/except fallback to hard-coded ``alpha=0.05`` normal constants is not
ported: :func:`cvar_parametric` always uses ``scipy.stats.norm`` directly.
The formulas themselves are unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = ["cvar_historic", "cvar_parametric"]


def cvar_historic(returns: pd.Series | np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Historic Expected Shortfall at level ``alpha`` (legacy
    ``_cvar_historic``): the average loss beyond the empirical VaR.

    Returns ``(var, cvar)``; both ``0.0`` when ``returns`` is empty after
    dropping NaN.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return 0.0, 0.0
    var = np.percentile(r, alpha * 100)
    tail = r[r <= var]
    cvar = tail.mean() if len(tail) else var
    return float(var), float(cvar)


def cvar_parametric(mu: float, sigma: float, alpha: float = 0.05) -> tuple[float, float]:
    """Gaussian parametric CVaR (legacy ``_cvar_parametric``); ``mu`` and
    ``sigma`` on the same horizon."""
    z = norm.ppf(alpha)
    phi = norm.pdf(z)
    var = mu + sigma * z
    cvar = mu - sigma * phi / alpha
    return float(var), float(cvar)
