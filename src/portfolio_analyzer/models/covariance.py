"""Covariance estimation shared by every analysis that needs it (legacy
``covarianza_lw``): Ledoit-Wolf shrinkage, on the estimation-frequency panel
(weekly by default — see ``prices.panel.estimation_panel``, which exists
precisely because European and US closes are asynchronous on daily bars).
"""

from __future__ import annotations

import pandas as pd
from pypfopt import risk_models

__all__ = ["ledoit_wolf"]


def ledoit_wolf(prices: pd.DataFrame, frequency: int) -> pd.DataFrame:
    """Ledoit-Wolf shrunk covariance of ``prices`` at ``frequency`` periods/year."""
    result: pd.DataFrame = risk_models.CovarianceShrinkage(
        prices, frequency=frequency
    ).ledoit_wolf()
    return result
