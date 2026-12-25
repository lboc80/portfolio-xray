"""Engine defaults, identical to the legacy ``MODEL_CONFIG``.

Every value here is a *model parameter* — a rate, a weight, a threshold, a
simulation size — or a market reference that is not specific to any
portfolio (factor proxies, crisis windows, the highlight group). Anything
that describes the user's holdings has no default and must be configured.
"""

from __future__ import annotations

from typing import Literal

# --- expected returns (mean-variance and frontier)
LONG_TERM_RETURN = 0.07
MU_SHRINK_HISTORICAL = 0.60
MU_SHRINK_ANCHOR = 0.40
MU_FLOOR = 0.01
MU_CAP = 0.10
MU_DISCOUNT = 0.65
HISTORY_YEARS = 10

# --- the single risk-free rate of the suite
RISK_FREE_RATE = 0.035

# --- Black-Litterman
BL_DELTA = 2.5
BL_OMEGA_METHOD: Literal["canonical", "idzorek"] = "canonical"
BL_PRIOR: Literal["portfolio", "capm"] = "portfolio"
BL_CONFIDENCE_DEFAULT = 0.25

# --- optimiser bounds
BOUNDS_DELTA = 0.05

# --- money-market funds (cash_like instruments)
MONEY_MARKET_WINDOW_DAYS = 91
MONEY_MARKET_FIXED_WEIGHT = True

# --- taxes (capital gains on funds) and the tax-aware mean-variance
TAX_DEFAULT_RATE = 0.26
MV_TAX_COST = True
MV_COST_HORIZON_YEARS = 10

# --- look-through
HOLDINGS_DIR = "holdings"
HOLDINGS_CACHE_DAYS = 7
HOLDINGS_TOP_N: int | None = 100
HOLDINGS_TOP_CHART = 30
HOLDINGS_MIN_COVERAGE = 0.50
HIGHLIGHT_GROUP_NAME = "Magnificent 7"
#: Anchored patterns matched against the upper-cased company name. Substring
#: matches would count "SUMITOMO METAL MINING" as META or "APPLE HOSPITALITY
#: REIT" as APPLE, hence the anchoring.
HIGHLIGHT_GROUP_PATTERNS: tuple[str, ...] = (
    r"APPLE([\s,]+INC\b.*)?",
    r"MICROSOFT\b.*",
    r"NVIDIA\b.*",
    r"AMAZON\b.*",
    r"ALPHABET\b.*",
    r"GOOGLE\b.*",
    r"META([\s,]+PLATFORMS\b.*)?",
    r"TESLA([\s,]+(INC|MOTORS)\b.*)?",
)

# --- overlaps
OVERLAP_MIN = 0.05
OVERLAP_MAX_PAIRS = 12
OVERLAP_VENN_PER_PAGE = 6

# --- Monte Carlo
MC_HORIZON_YEARS = 10
MC_N_SIMULATIONS = 10_000
MC_N_SIM_MULTIVARIATE = 5_000
MC_STEPS_PER_YEAR = 12
MC_BLOCK = 3
MC_SEED = 42
MC_CONTRIBUTION = 0.0
MC_MIN_MONTHS = 24
MC_MU_CAP = 0.12
MC_MU_FLOOR = -0.02
MC_MU_DEFAULT = 0.07
MC_MU_DISCOUNT = 0.70
MC_REBALANCING: Literal["annual", "semiannual"] | None = "annual"
MC_MARKET_HISTORY_PROXIES: tuple[str, ...] = ("URTH", "ACWI", "IWDA.L")

# --- price history
MIN_MONTHS_DIRECT = 24
SPIKE_THRESHOLD: float | None = 0.08
FIXED_INCOME_VOL_DEFAULT = 0.04

# --- efficient frontier
EF_N_PORTFOLIOS = 100_000
EF_SEED = 42

# --- rolling metrics
ROLLING_WINDOWS_MONTHS: tuple[int, ...] = (12, 36, 60)

# --- rules-engine thresholds
T_RATIO_AMPLIFY = 1.30
T_RATIO_DILUTE = 0.80
T_ENB_FRACTION = 0.50
T_USD_HIGH = 0.45
T_HIGHLIGHT_HIGH = 0.10
T_HIGHLIGHT_OVERWEIGHT = 0.05
T_OVERLAP_HIGH = 0.50
T_US_HOLDINGS_HIGH = 0.55
T_MAXDD_SEVERE = -0.40
T_SHARPE_GAP = 0.30
T_BELOW_CAPITAL_PROB = 0.20

# --- stress test
STRESS_MARKET_PROXY = "ACWI"
STRESS_MIN_COVERAGE = 0.90
STRESS_HISTORICAL: tuple[dict[str, str | float], ...] = (
    {
        "name": "Global financial crisis 2008",
        "start": "2007-10-09",
        "end": "2009-03-09",
        "rate_shock_bps": -200,
        "description": "S&P 500 peak 9 Oct 2007 to trough 9 Mar 2009",
    },
    {
        "name": "Covid crash 2020",
        "start": "2020-02-19",
        "end": "2020-03-23",
        "rate_shock_bps": -150,
        "description": "Sudden five-week crash, Feb-Mar 2020",
    },
    {
        "name": "Bear market 2022",
        "start": "2022-01-03",
        "end": "2022-10-12",
        "rate_shock_bps": 250,
        "description": "2022 sell-off: inflation, rising rates, growth down",
    },
)

# --- factor exposure
FACTOR_PROXIES: dict[str, str] = {
    "Value": "VLUE",
    "Growth": "MGK",
    "Momentum": "MTUM",
    "Quality": "QUAL",
    "Size": "IWM",
    "Low Volatility": "USMV",
}
FACTOR_MARKET_PROXY = "ACWI"
