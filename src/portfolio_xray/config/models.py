"""Configuration models.

Everything the legacy script kept in module-level dictionaries lives here as
typed, validated models. Portfolio-specific facts (which instruments, their
bounds, proxies, currency maps, holdings sources, bonds, views, what-if
scenarios) have no defaults: they must come from the YAML file. Engine
parameters (rates, shrinkage weights, thresholds, simulation sizes) have the
legacy defaults, declared in :mod:`portfolio_xray.config.defaults` and
overridable field by field.

Cross-field checks that need the whole configuration (bounds feasibility,
benchmark present, proxies declared) live in :mod:`portfolio_xray.config.loader`.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from portfolio_xray.config import defaults as d

__all__ = [
    "AppConfig",
    "BlackLittermanConfig",
    "BondConfig",
    "BondKind",
    "BorsaItalianaConfig",
    "BoundsMode",
    "EtfCompareSource",
    "FactorShock",
    "FactorsConfig",
    "FrontierConfig",
    "FrontierScenario",
    "GenericCsvMapping",
    "HighlightGroup",
    "HistoricalScenario",
    "HoldingsSource",
    "InstrumentConfig",
    "IsharesSource",
    "LookthroughConfig",
    "MixPart",
    "MixSource",
    "ModelConfig",
    "MonteCarloConfig",
    "OpenFigiConfig",
    "OverlapConfig",
    "ParametricScenario",
    "PortfolioConfig",
    "ReportConfig",
    "ScenariosConfig",
    "SourcesConfig",
    "SsgaSource",
    "StaticHolding",
    "StaticSource",
    "StepUpPeriod",
    "StressConfig",
    "ThresholdsConfig",
    "ViewConfig",
    "XtrackersSource",
    "parse_fraction",
]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def parse_fraction(value: float | int | str) -> float:
    """``"4%"``, ``"25 %"``, ``4`` (meaning 4 %) or ``0.04`` → ``0.04``.

    Mirrors the legacy ``_pct_to_float``: numbers above one are percentages.
    """
    if isinstance(value, str):
        text = value.strip().replace("%", "").strip()
        return float(text) / 100.0
    f = float(value)
    return f / 100.0 if f > 1.0 else f


Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
Isin = Annotated[str, Field(pattern=r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")]


# ----------------------------------------------------------------- holdings sources
class _SourceBase(_Model):
    name: str | None = None
    """Label shown in the report (defaults to the source type)."""
    note: Literal["direct", "proxy", "partial"] | None = None
    """``direct``: the fund's own data; ``proxy``: an equivalent fund on the
    same index; ``partial``: only the largest holdings are known."""


class IsharesSource(_SourceBase):
    type: Literal["ishares"] = "ishares"
    product_id: int
    slug: str = "fund"


class XtrackersSource(_SourceBase):
    type: Literal["xtrackers"] = "xtrackers"
    isin: Isin


class SsgaSource(_SourceBase):
    type: Literal["ssga"] = "ssga"
    ticker: str
    """Ticker as in the SPDR download link, e.g. ``spy5-gy``."""


class EtfCompareSource(_SourceBase):
    """Holdings from the etfcompare.eu fund API, looked up by ISIN."""

    type: Literal["etfcompare"] = "etfcompare"
    isin: Isin | None = None
    """Fund ISIN; omitted, the instrument's own ISIN is used."""


class StaticHolding(_Model):
    name: str
    country: str
    weight: float = Field(gt=0)
    """Percent of the fund."""


class StaticSource(_SourceBase):
    type: Literal["static"] = "static"
    as_of: date | None = None
    holdings: list[StaticHolding]
    residuals: list[tuple[str, float]] = []
    """Undetailed remainder by country ``(country, percent)``."""
    sector: str | None = None
    """Sector assigned to every holding of a single-sector fund."""


class MixPart(_Model):
    source: HoldingsSource
    weight: Fraction


class MixSource(_SourceBase):
    type: Literal["mix"] = "mix"
    parts: list[MixPart]


HoldingsSource = Annotated[
    IsharesSource | XtrackersSource | SsgaSource | EtfCompareSource | StaticSource | MixSource,
    Field(discriminator="type"),
]
MixPart.model_rebuild()
MixSource.model_rebuild()


# ----------------------------------------------------------------- instruments
class InstrumentConfig(_Model):
    """Everything the engine needs to know about one fund or stock."""

    ticker: str | None = None
    """Price ticker (Yahoo style, e.g. ``EUNL.DE``). When omitted it is
    resolved from the ISIN through OpenFIGI."""
    ticker_alternatives: list[str] = []
    """Same instrument on other exchanges, tried when the ticker has no data."""
    label: str | None = None
    """Short display name; defaults to the ticker without exchange suffix."""
    bounds: tuple[Fraction, Fraction] | None = None
    """``(min, max)`` weight in the optimised sleeve (required in fixed mode)."""
    proxy: str | None = None
    """Long-history proxy ticker used to extend a short series and to replay
    historical scenarios."""
    proxy_fallback: str | None = None
    beta_fallback: float = 1.0
    """Beta versus the market proxy when it cannot be estimated."""
    cash_like: bool = False
    """Money-market instrument: no historical replay, beta zero, expected
    return capped at the risk-free rate."""
    currency_exposure: dict[str, Fraction] | None = None
    """Approximate currency weights (``USD``, ``EUR``, ``JPY``, ``GBP``,
    ``CHF``, ``CAD``, ``EM``, ``OTHER``); sum ≈ 1."""
    currency_reliability: Literal["high", "medium", "low"] | None = None
    holdings_sources: list[HoldingsSource] = []
    """Look-through sources tried in order."""
    holdings_reject_countries: list[str] = []
    """A holdings file that contains any of these countries is rejected as the
    wrong fund (e.g. South Korea in a FTSE Emerging Markets file, which
    excludes it); the next source is tried."""
    tax_rate: Fraction | None = None
    """Capital-gains tax rate on this instrument (e.g. 0.142 for a
    money-market fund with a government-bond whitelist); ``None`` = the model's
    ``tax_default_rate``."""

    @field_validator("bounds")
    @classmethod
    def _bounds_ordered(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is not None and v[0] > v[1]:
            raise ValueError(f"bounds min {v[0]} > max {v[1]}")
        return v


BondKind = Literal["zero_coupon", "fixed_coupon", "step_up"]


class StepUpPeriod(_Model):
    start: date
    end: date
    rate: float
    """Annual coupon rate as a fraction (``0.0325`` = 3.25 %)."""


class BondConfig(_Model):
    isin: Isin
    name: str
    kind: BondKind
    nominal: float = Field(gt=0)
    """Nominal held, in currency units: configured, or inferred from the export."""
    maturity: date
    coupon_pct: float = 0.0
    """Annual coupon in percent for ``fixed_coupon`` bonds."""
    coupon_freq: int | None = Field(default=None, ge=1, le=12)
    """Coupons per year; defaults to 4 for step-ups and 2 otherwise."""
    step_up: list[StepUpPeriod] = []
    final_premium_pct: float = 0.0
    """Loyalty premium paid at maturity, percent of nominal."""
    accrual_start: date | None = None
    """Issue / first accrual date; bounds the backward coupon schedule."""
    annual_vol: float | None = Field(default=None, ge=0)
    """Estimated annual price volatility; defaults to the model's fixed-income
    proxy volatility."""
    duration: float | None = Field(default=None, ge=0)
    """Modified duration override; computed from the cash flows when absent."""
    currency: str = "EUR"

    @property
    def effective_coupon_freq(self) -> int:
        if self.coupon_freq is not None:
            return self.coupon_freq
        return 4 if self.step_up else 2

    @model_validator(mode="after")
    def _kind_consistency(self) -> BondConfig:
        if self.kind == "step_up" and not self.step_up:
            raise ValueError(f"{self.isin}: step_up bond needs step_up periods")
        if self.kind != "step_up" and self.step_up:
            raise ValueError(f"{self.isin}: step_up periods given for a {self.kind} bond")
        if self.kind == "zero_coupon" and self.coupon_pct:
            raise ValueError(f"{self.isin}: zero_coupon bond with a coupon")
        return self


# ----------------------------------------------------------------- views and scenarios
class ViewConfig(_Model):
    """A Black-Litterman view. ``benchmark`` set → relative view."""

    asset: str
    """ISIN or ticker of the instrument."""
    benchmark: str | None = None
    expected_return: float
    """Absolute annual return, or outperformance over ``benchmark``."""
    confidence: float = Field(default=d.BL_CONFIDENCE_DEFAULT, gt=0, le=1)

    @field_validator("expected_return", "confidence", mode="before")
    @classmethod
    def _fraction(cls, v: float | int | str) -> float:
        return parse_fraction(v)

    @property
    def is_relative(self) -> bool:
        return self.benchmark is not None


class FrontierScenario(_Model):
    """A what-if reallocation evaluated on the efficient frontier."""

    name: str
    sell: dict[str, float | Literal["all"]] = {}
    """Instrument → amount to sell (currency units) or ``"all"``."""
    buy: dict[str, Fraction] = {}
    """Instrument → share of the proceeds (sums to one)."""
    new_money: float = 0.0


class HistoricalScenario(_Model):
    name: str
    start: date
    end: date
    rate_shock_bps: int = 0
    description: str = ""


class FactorShock(_Model):
    ticker: str
    """Yahoo ticker of the factor index (e.g. ``QQQ`` for tech/growth)."""
    shock: float
    """Total shock of the factor index; the part beyond ``beta * market_shock``
    is applied through each instrument's estimated sensitivity."""


class ParametricScenario(_Model):
    name: str
    market_shock: float
    rate_shock_bps: int = 0
    factor: FactorShock | None = None
    """Optional sector/factor shock on top of the market shock. Each
    instrument's sensitivity is estimated by regression (5 years, weekly,
    factor purged of the market), so nothing is written per instrument."""
    extra: dict[str, float] = {}
    """Instrument → additional shock on top of the market and factor shocks."""
    description: str = ""


class ScenariosConfig(_Model):
    core: list[str] = []
    """Core instruments (ISIN, ticker or ticker without suffix), in order of
    preference: the first one held is the destination of the generated what-if
    scenarios (sell each satellite, all satellites, merge the other core
    funds). Satellites are the held funds that are neither core nor
    ``cash_like``."""
    frontier: list[FrontierScenario] = []
    """Extra hand-written scenarios, appended to the generated ones."""


# ----------------------------------------------------------------- model parameters
class BlackLittermanConfig(_Model):
    delta: float = d.BL_DELTA
    prior_rf: float | None = None
    """Risk-free rate of the prior; ``None`` = the single risk-free rate."""
    omega_method: Literal["canonical", "idzorek"] = d.BL_OMEGA_METHOD
    prior: Literal["portfolio", "capm"] = d.BL_PRIOR
    benchmark: str | None = None
    """Instrument used as the market for the CAPM prior and as the reference
    for the highlight-group comparison (ISIN or ticker)."""
    default_confidence: float = d.BL_CONFIDENCE_DEFAULT


BoundsMode = Literal["fixed", "weight_pm_5", "weight_pm_30", "weight_pm", "weight_rel_30"]


class HighlightGroup(_Model):
    """A named group of companies to single out in the look-through
    (the legacy "Magnificent 7")."""

    name: str = d.HIGHLIGHT_GROUP_NAME
    patterns: list[str] = list(d.HIGHLIGHT_GROUP_PATTERNS)
    """Anchored regular expressions matched against the upper-cased name."""


class LookthroughConfig(_Model):
    enabled: bool = True
    holdings_dir: str = d.HOLDINGS_DIR
    cache_days: int = d.HOLDINGS_CACHE_DAYS
    top_n: int | None = d.HOLDINGS_TOP_N
    top_chart: int = d.HOLDINGS_TOP_CHART
    save_csv: bool = False
    min_coverage: Fraction = d.HOLDINGS_MIN_COVERAGE
    highlight_group: HighlightGroup = HighlightGroup()


class OverlapConfig(_Model):
    enabled: bool = True
    min_share: Fraction = d.OVERLAP_MIN
    max_pairs: int = d.OVERLAP_MAX_PAIRS
    venn_per_page: int = d.OVERLAP_VENN_PER_PAGE


class MonteCarloConfig(_Model):
    horizon_years: int = d.MC_HORIZON_YEARS
    n_simulations: int = d.MC_N_SIMULATIONS
    n_simulations_multivariate: int = d.MC_N_SIM_MULTIVARIATE
    steps_per_year: int = d.MC_STEPS_PER_YEAR
    block: int = d.MC_BLOCK
    seed: int = d.MC_SEED
    contribution: float = d.MC_CONTRIBUTION
    """Amount added to the equity sleeve at every step."""
    min_months: int = d.MC_MIN_MONTHS
    mu_cap: float = d.MC_MU_CAP
    mu_floor: float = d.MC_MU_FLOOR
    mu_default: float = d.MC_MU_DEFAULT
    mu_discount: float = d.MC_MU_DISCOUNT
    rebalancing: Literal["annual", "semiannual"] | None = d.MC_REBALANCING
    market_history_proxies: list[str] = list(d.MC_MARKET_HISTORY_PROXIES)
    """Long-history market proxies tried in order for the bootstrap base."""


class FrontierConfig(_Model):
    n_portfolios: int = d.EF_N_PORTFOLIOS
    seed: int = d.EF_SEED


class ThresholdsConfig(_Model):
    """Thresholds of the rules engine (conclusions section)."""

    ratio_amplify: float = d.T_RATIO_AMPLIFY
    ratio_dilute: float = d.T_RATIO_DILUTE
    enb_fraction: float = d.T_ENB_FRACTION
    usd_high: float = d.T_USD_HIGH
    highlight_high: float = d.T_HIGHLIGHT_HIGH
    highlight_overweight: float = d.T_HIGHLIGHT_OVERWEIGHT
    overlap_high: float = d.T_OVERLAP_HIGH
    us_holdings_high: float = d.T_US_HOLDINGS_HIGH
    maxdd_severe: float = d.T_MAXDD_SEVERE
    sharpe_gap: float = d.T_SHARPE_GAP
    below_capital_prob: float = d.T_BELOW_CAPITAL_PROB


class StressConfig(_Model):
    market_proxy: str = d.STRESS_MARKET_PROXY
    historical: list[HistoricalScenario] = [HistoricalScenario(**s) for s in d.STRESS_HISTORICAL]
    parametric: list[ParametricScenario] = []
    """Parametric scenarios reference instruments, so they have no default."""


class FactorsConfig(_Model):
    proxies: dict[str, str] = dict(d.FACTOR_PROXIES)
    """Factor name → long-only ETF proxy ticker."""
    market_proxy: str = d.FACTOR_MARKET_PROXY


class ModelConfig(_Model):
    # expected returns (mean-variance and frontier)
    long_term_return: float = d.LONG_TERM_RETURN
    mu_shrink_historical: float = d.MU_SHRINK_HISTORICAL
    mu_shrink_anchor: float = d.MU_SHRINK_ANCHOR
    mu_floor: float = d.MU_FLOOR
    mu_cap: float = d.MU_CAP
    mu_discount: float = d.MU_DISCOUNT
    history_years: int = d.HISTORY_YEARS
    risk_free_rate: float = d.RISK_FREE_RATE
    """The single risk-free rate of the whole suite."""
    black_litterman: BlackLittermanConfig = BlackLittermanConfig()
    bounds_mode: BoundsMode = "fixed"
    bounds_delta: float = d.BOUNDS_DELTA
    money_market_window_days: int = d.MONEY_MARKET_WINDOW_DAYS
    """Window (calendar days) over which a money-market fund's yield is measured."""
    money_market_fixed_weight: bool = d.MONEY_MARKET_FIXED_WEIGHT
    """Keep ``cash_like`` instruments at their current weight in every optimiser."""
    tax_default_rate: float = d.TAX_DEFAULT_RATE
    """Capital-gains rate for funds without their own ``tax_rate``."""
    mv_tax_cost: bool = d.MV_TAX_COST
    """Also run the mean-variance optimisation with the tax cost of selling."""
    mv_cost_horizon_years: int = d.MV_COST_HORIZON_YEARS
    """The tax paid once on a sale is spread over this many years."""
    weekly_covariance: bool = True
    proxy_extension: bool = True
    proxies_in_eur: bool = True
    min_months_direct: int = d.MIN_MONTHS_DIRECT
    spike_threshold: float | None = d.SPIKE_THRESHOLD
    """Daily jump beyond which a price that reverts within five days is
    treated as bad data; ``None`` disables the filter."""
    fixed_income_vol_default: float = d.FIXED_INCOME_VOL_DEFAULT
    rolling_windows_months: tuple[int, ...] = d.ROLLING_WINDOWS_MONTHS
    monte_carlo: MonteCarloConfig = MonteCarloConfig()
    frontier: FrontierConfig = FrontierConfig()
    stress: StressConfig = StressConfig()
    factors: FactorsConfig = FactorsConfig()
    lookthrough: LookthroughConfig = LookthroughConfig()
    overlap: OverlapConfig = OverlapConfig()
    thresholds: ThresholdsConfig = ThresholdsConfig()

    @property
    def bl_rf(self) -> float:
        """Risk-free rate used in the Black-Litterman prior."""
        rf = self.black_litterman.prior_rf
        return self.risk_free_rate if rf is None else rf


# ----------------------------------------------------------------- sources, import, report
class OpenFigiConfig(_Model):
    enabled: bool = True
    api_key_env: str = "OPENFIGI_API_KEY"
    """Environment variable holding the optional API key (never in files)."""
    cache_file: str | None = None
    """JSON file caching ISIN → ticker answers."""


class BorsaItalianaConfig(_Model):
    enabled: bool = True
    """Ask Borsa Italiana for the terms of the bonds it lists."""
    cache_days: int = Field(default=7, ge=0)


class SourcesConfig(_Model):
    etf_price_sources: list[Literal["justetf", "yahoo"]] = ["justetf", "yahoo"]
    """Price sources for the portfolio instruments, in order of preference."""
    fx_from_ecb: bool = True
    ticker_currency_overrides: dict[str, str] = {}
    """Quote currency of tickers the exchange-suffix rule gets wrong."""
    openfigi: OpenFigiConfig = OpenFigiConfig()
    borsa_italiana: BorsaItalianaConfig = BorsaItalianaConfig()
    price_cache_dir: str | None = None
    price_cache_days: int = 1


class GenericCsvMapping(_Model):
    """Column mapping for ``importers.generic_csv``."""

    separator: str = ","
    decimal: str = "."
    thousands: str | None = None
    encoding: str = "utf-8-sig"
    date_format: str | None = None
    columns: dict[
        Literal["isin", "name", "quantity", "value", "price", "average_cost", "currency", "symbol"],
        str,
    ]
    """Canonical field → column header (``isin``, ``quantity`` and ``value``
    are required)."""
    total_value_field: str | None = None
    """Header-line prefix declaring the portfolio total, if any."""
    extraction_date_field: str | None = None

    @model_validator(mode="after")
    def _required_columns(self) -> GenericCsvMapping:
        missing = {"isin", "quantity", "value"} - set(self.columns)
        if missing:
            raise ValueError(f"generic CSV mapping lacks columns: {sorted(missing)}")
        return self


class PortfolioConfig(_Model):
    importer: Literal["auto", "directa", "generic_csv"] = "auto"
    unknown_isin: Literal["error", "warn"] = "error"
    """What to do with an export line whose ISIN has no configuration."""
    currency: str = "EUR"
    generic_csv: GenericCsvMapping | None = None


class ReportConfig(_Model):
    language: Literal["en", "it"] = "en"
    title: str = "Portfolio analysis"
    sections: list[str] | None = None
    """Subset of sections to run (names or 1-based numbers); ``None`` = all."""


class AppConfig(_Model):
    """The whole configuration file."""

    portfolio: PortfolioConfig = PortfolioConfig()
    instruments: dict[Isin, InstrumentConfig] = {}
    bonds: list[BondConfig] = []
    views: list[ViewConfig] = []
    scenarios: ScenariosConfig = ScenariosConfig()
    model: ModelConfig = ModelConfig()
    sources: SourcesConfig = SourcesConfig()
    report: ReportConfig = ReportConfig()

    # ----------------------------------------------------------------- lookups
    @property
    def bond_isins(self) -> set[str]:
        return {b.isin for b in self.bonds}

    def bond(self, isin: str) -> BondConfig | None:
        return next((b for b in self.bonds if b.isin == isin), None)

    def ticker_of(self, isin: str) -> str | None:
        inst = self.instruments.get(isin)
        return inst.ticker if inst else None

    def isin_of(self, ticker: str) -> str | None:
        return next((i for i, c in self.instruments.items() if c.ticker == ticker), None)

    def resolve_key(self, key: str) -> str | None:
        """Accept an ISIN, a ticker or a ticker without exchange suffix and
        return the ISIN, or ``None`` when unknown."""
        if key in self.instruments:
            return key
        isin = self.isin_of(key)
        if isin:
            return isin
        upper = key.upper()
        for i, c in self.instruments.items():
            if c.ticker and c.ticker.split(".")[0].upper() == upper:
                return i
        return None

    @model_validator(mode="after")
    def _no_bond_instrument_clash(self) -> AppConfig:
        clash = self.bond_isins & set(self.instruments)
        if clash:
            raise ValueError(f"ISIN configured both as bond and instrument: {sorted(clash)}")
        return self
