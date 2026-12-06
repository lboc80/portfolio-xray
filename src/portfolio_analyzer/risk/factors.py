"""Factor beta regression (legacy ``run_factor_exposure``, minus the print/
chart and minus the per-asset series selection with proxy fallback for young
listings, which is the caller's job: this module receives already-resolved
weekly log-return series, one entry per ticker that has a usable series).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

import numpy as np
import pandas as pd

from portfolio_analyzer.diagnostics import Diagnostics

__all__ = ["factor_betas"]

_MIN_OBSERVATIONS = 30


def factor_betas(
    asset_returns: Mapping[str, pd.Series],
    factor_returns: Mapping[str, pd.Series],
    market_returns: pd.Series,
    weights: Mapping[str, float],
    cash_like: Collection[str] = (),
    diagnostics: Diagnostics | None = None,
) -> dict[str, float]:
    """Portfolio-level beta to each factor, controlling for the market
    (legacy ``run_factor_exposure``'s regression logic).

    For each factor, a bivariate OLS (``y = a + b_f * factor + b_m *
    market``) is fit per asset on the common non-missing period of
    ``(asset_returns[t], factor_series, market_returns)``; ``b_f`` is the
    asset's beta to that factor. A ticker in ``cash_like`` gets beta 0 with no
    diagnostic (legacy's intentional silent case); a ticker absent from
    ``asset_returns``, or whose aligned history has fewer than 30
    observations, gets beta 0 and is recorded as excluded; a failed
    least-squares solve (any exception) also falls back to beta 0. The
    portfolio beta is the per-asset betas dot the portfolio weights, in the
    order of ``list(weights)``.
    """
    assets = list(weights)
    w = np.array([weights[t] for t in assets], dtype=float)
    w = w / w.sum()

    beta_port: dict[str, float] = {}
    for factor_name, factor_series in factor_returns.items():
        betas: list[float] = []
        excluded: list[str] = []
        for t in assets:
            if t in cash_like:
                betas.append(0.0)
                continue
            if t not in asset_returns:
                betas.append(0.0)
                excluded.append(t)
                continue
            aligned = pd.concat([asset_returns[t], factor_series, market_returns], axis=1).dropna()
            if len(aligned) < _MIN_OBSERVATIONS:
                betas.append(0.0)
                excluded.append(t)
                continue
            ones = np.ones(len(aligned))
            factor_aligned = aligned.iloc[:, 1].to_numpy()
            market_aligned = aligned.iloc[:, 2].to_numpy()
            x = np.column_stack([ones, factor_aligned, market_aligned])
            y = aligned.iloc[:, 0].to_numpy()
            try:
                coef, *_ = np.linalg.lstsq(x, y, rcond=None)
                betas.append(float(coef[1]))
            except Exception:
                betas.append(0.0)
        beta_port[factor_name] = float(w @ np.array(betas))
        if excluded and diagnostics is not None:
            diagnostics.warn(
                "factor_beta_excluded",
                f"{factor_name}: beta not estimable (set to 0) for {', '.join(excluded)}",
                factor=factor_name,
                excluded=excluded,
            )
    return beta_port
