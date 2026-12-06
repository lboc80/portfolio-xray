"""Marginal/component/percentage risk contribution and diversification
metrics (legacy ``_rd_decomponi``, ``_rd_diversificazione``).

The equity/fixed-income blend (legacy ``_rd_effetto_bond``) is not
reimplemented here: it is the same arithmetic as the Black-Litterman/MV
"total performance" blend, and lives once in
``portfolio_analyzer.models.blend.bond_effect`` /
``portfolio_analyzer.models.blend.FixedIncomePosition``. A caller that wants
the bond dilution of this decomposition's ``portfolio_vol`` should call that
function directly with the equity share/vol computed here.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = ["decompose", "diversification_metrics"]


def decompose(
    cov: pd.DataFrame, values: Mapping[str, float]
) -> tuple[pd.DataFrame, float, np.ndarray, np.ndarray]:
    """Risk decomposition of a portfolio given its covariance matrix and
    capital values (legacy ``_rd_decomponi``).

    Returns ``(df, portfolio_vol, weights, asset_vols)`` where ``df`` has
    columns ``Ticker, Peso_cap, Vol_singola, MCTR, CCTR, Pct_rischio, Ratio``
    sorted by ``Pct_rischio`` descending, and ``weights``/``asset_vols``
    align with ``cov.columns`` (unsorted, capital-weight order).
    """
    tickers = list(cov.columns)
    w = np.array([values[t] for t in tickers], dtype=float)
    w = w / w.sum()

    sigma = cov.to_numpy()
    vol_p = float(np.sqrt(w @ sigma @ w))
    mctr = (sigma @ w) / vol_p
    cctr = w * mctr
    pct_risk = cctr / vol_p
    vol_asset = np.sqrt(np.diag(sigma))

    df = (
        pd.DataFrame(
            {
                "Ticker": tickers,
                "Peso_cap": w,
                "Vol_singola": vol_asset,
                "MCTR": mctr,
                "CCTR": cctr,
                "Pct_rischio": pct_risk,
                "Ratio": pct_risk / w,
            }
        )
        .sort_values("Pct_rischio", ascending=False)
        .reset_index(drop=True)
    )
    return df, vol_p, w, vol_asset


def diversification_metrics(
    df: pd.DataFrame, weights: np.ndarray, asset_vols: np.ndarray, portfolio_vol: float
) -> dict[str, float]:
    """Diversification ratio and effective number of bets (legacy
    ``_rd_diversificazione``)."""
    return {
        "div_ratio": float(weights @ asset_vols) / portfolio_vol,
        "enb": 1.0 / float(np.sum(df["Pct_rischio"].to_numpy() ** 2)),
        "n_asset": float(len(weights)),
    }
