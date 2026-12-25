# Method

What the analysis computes and, more importantly, the choices behind it. The
defaults quoted here live in `src/portfolio_xray/config/defaults.py` and
can be overridden in the configuration file.

None of this is advice. The numbers are estimates built on past prices and on
assumptions you can read below; see [DISCLAIMER.md](../DISCLAIMER.md).

## 1. Covariance: Ledoit-Wolf on weekly returns

The covariance matrix of the funds drives the optimisers, the risk
decomposition and the Black-Litterman prior. It is estimated with the
Ledoit-Wolf shrinkage estimator (through PyPortfolioOpt), which pulls the noisy
sample covariance towards a structured target. With a handful of funds and a
few years of history the sample covariance is unstable; the shrunk one is not.

It is estimated on **weekly** returns (Friday closes), not daily ones. European
and US exchanges close at different times, so a daily series makes two funds
that hold the same companies look less correlated than they are: the US fund
reacts to news a day after the European one. A weekly bar absorbs that
offset. Weekly returns are annualised with a fixed factor of 52, so that windows
of different years annualise the same way. Set `weekly_covariance: false` to
use daily bars (factor 252).

## 2. Expected returns

The historical annualised return (CAGR) of each fund is a poor forecast, so it
is shrunk towards a long-term anchor, clipped to a plausible band and then
discounted:

```
mu = clip(0.60 * CAGR + 0.40 * anchor, 1 %, 10 %) * 0.65
```

(defaults: `mu_shrink_historical`, `mu_shrink_anchor`, `mu_floor`, `mu_cap`,
`mu_discount`). The same estimator feeds the mean-variance optimiser and the
efficient frontier, so their Sharpe ratios can be compared.

**Money-market funds** are the exception: they are not expected to earn the
anchor. Their return is the yield measured on the last 91 days of prices,
compounded over the actual span. A measurement outside -2 % to 15 % is treated
as bad data, and so is a series that is missing or too short; in those cases the
risk-free rate is used and a diagnostic says so. By default they also keep
their current weight in every optimiser (`money_market_fixed_weight`).

## 3. Bonds stay outside the covariance

Individual bonds have little or no useful price history: a bond's price drifts
to par as it ages, so its return series says little about the next year. They
are therefore left out of the covariance matrix and handled separately:

- the **return** of a bond is its yield to maturity, computed from its cash
  flows and the settlement date;
- the **volatility** is the `annual_vol` you give for that bond, or
  `fixed_income_vol_default` (4 %) when you give none; it is an input, not an
  estimate from prices;
- the equity sleeve and the fixed-income sleeve are then combined **assuming
  zero correlation between them**:

```
vol_total = sqrt( (share_equity * vol_equity)^2 + (share_bonds * vol_bonds)^2 )
```

Zero correlation is a declared assumption, not a fitted value. It is
convenient and often not far off, but in a rate shock stocks and bonds can fall
together, and the stress test (which applies the shock to both) is the place
to look for that. The same blend is used for the optimiser results, for the
Black-Litterman result and for the "how much do the bonds dilute the equity
risk" figure in the risk section.

## 4. Short histories: the splice

A fund launched two years ago has too little data for a covariance estimate or
a historical replay. If you name a proxy for it (`proxy` in the fund's
configuration, plus an optional `proxy_fallback`), the fund is extended
backwards:

1. the proxy's **returns** before the fund's first return are taken;
2. they are concatenated with the fund's own returns;
3. a price index (base 100) is rebuilt from the joined returns.

It splices **returns, not prices**, because the two series sit at different
price levels and a price splice would create a fake jump on the joining day.
Joining returns keeps continuity and relative amplitude, which is what
covariance and volatility need; the absolute level of the rebuilt index means
nothing.

The extension is skipped when the fund already has enough history (five times
`min_months_direct`, 24 months by default) or when the proxy adds nothing
earlier. Before the splice, the fund's own returns are compared with the
proxy's and any that diverge persistently (a level shift from a data error or a
currency mix-up) are replaced by the proxy's; the report lists how many. The
history source of each fund (`direct`, `extended:<proxy>`, `proxy:<proxy>`) is
shown in the report. Proxies are converted to euro when `proxies_in_eur` is
true, so that a US-dollar index does not add currency noise to a euro fund.

The proxy is an assumption: the extended part is what the proxy did, not what
the fund would have done. Pick a proxy that tracks the same market.

## 5. One risk-free rate

`risk_free_rate` (3.5 % by default) is the single risk-free rate of the whole
analysis. It is used for the Sharpe ratio of the optimisers, of the frontier,
of the rolling windows, of the Monte Carlo and of the blended portfolio, and,
unless you set `black_litterman.prior_rf`, for the Black-Litterman prior. Two
rates in one report would make Sharpe ratios of different sections impossible
to compare, so the tool does not use two by accident. It is a number you
choose; there is no live feed.

## 6. Black-Litterman and the canonical Omega

The prior is the market-implied return (reverse optimisation with risk
aversion `delta`, 2.5 by default): either from your current weights
(`prior: portfolio`) or from a benchmark fund standing in for the market
(`prior: capm`). Your views, absolute ("fund A returns 8 %") or relative ("A
beats B by 2 %"), are blended in with a confidence between 0 and 1.

The uncertainty of each view is the matrix Omega. Two methods are available
(`omega_method`):

- **canonical** (default): a diagonal Omega with `(1 - c) / c` for a view of
  confidence `c`;
- **idzorek**: Omega is derived so that the stated confidence is the share of
  the way the posterior moves from the prior to the view.

**The caveat.** The canonical value `(1 - c) / c` is a pure number, while the
uncertainty it stands for is a variance of annual returns, which for a single
fund is of the order of `tau x variance` (a few thousandths). At `c = 0.25`
Omega is 3, orders of magnitude larger than that, so such a view barely moves
the posterior. At confidences near 1 the view dominates. Confidence is
therefore not "how sure am I" in a calibrated sense: it is a dial whose effect
depends on the covariance. This is why the report prints, for every view, the
prior, the posterior, the stated `Q`, how much of the gap the posterior closed
and the Omega beside `tau x P Sigma P'`. Read that table, not the confidence
number. If you want confidence to mean what it says, use `idzorek`.

With no views the posterior equals the prior and the optimisation is run on it
directly.

## 7. Optimisers and the frontier

Mean-variance and Black-Litterman optimise for the maximum Sharpe ratio,
falling back to minimum volatility when the max-Sharpe solve fails; a
diagnostic says when that happened. Per-fund bounds come from `bounds_mode`
(default `fixed`: a band of +/- 5 points, `bounds_delta`, around the current
weight). The tax-aware variant spreads the capital-gains tax paid on a sale over
`mv_cost_horizon_years` (10) so that a sale has to earn back its cost.

## 8. Look-through and the overlap rule

Each fund is expanded into its holdings, which are aggregated by company,
country and sector. A fund whose holdings are missing is **never**
redistributed over the other funds: it appears as an explicit "data not
available" row and lowers the coverage figure, which the report states.
Bond, commodity and other non-equity funds are not looked through at all, so
"share of the equity" is about equity funds only. The asset class comes from the
fund facts; for a fund you configure yourself, set `asset_class`.

Two holdings are the same company when they share an ISIN or when their names,
without legal form and share class, are equal.

**Overlap** between two funds answers "how much of these two is the same
thing, in euro". For every company held by both, the common part is the
**smaller** of the two amounts invested; summed over all companies it is the
shared amount. Taking the smaller is what makes the figure additive and
readable as money: if fund A holds 1,000 EUR of a company and fund B holds 300
EUR, 300 EUR is in common, not 650 or 1,300. It is also the area where the two
circles intersect in the Venn diagram (circle area = amount invested). Only the
itemised holdings count; residual rows ("other", cash) are not companies.
The shared amount is also given as a share of each fund.

Those figures depend on how much you invest in each fund: a small factor fund
next to a large world fund looks almost entirely contained in it, even when it
weighs its companies very differently. The **overlap of the weights** answers
the other question, "are these two the same fund?": it is the sum, company by
company, of the smaller of the two weights *inside the funds*, so it does not
change with the amounts (100 % = the same fund). The conclusions call two funds
duplicates only on this figure (`thresholds.overlap_high`, 50 %); a small fund
contained in a big one with different weights is reported as a tilt. When only
part of a fund is itemised the figure is a lower bound.

The portfolio-level summary counts a company as multiple when more than one
fund holds it, and measures the "double" money as what exceeds the largest
single holding of that company.

## 9. Risk, stress and Monte Carlo

- **Historical replay** applies the returns of past episodes to today's
  weights; funds that did not exist then are covered by their proxy, and what
  could not be covered is reported as such, not zeroed silently. When less than
  90 % of the portfolio has data (`stress.min_coverage`) the scenario has no loss
  figure (n/a) and stays out of the average; above that, the loss is that of the
  covered part and is marked as underestimated.
- **Parametric scenarios** apply a market shock, an optional factor shock
  (sensitivities from a 5-year weekly regression, the factor purged of the
  market), a rate shock on bonds through their modified duration (the price moves by
  about `-duration x shock`), and per-fund extras.
- **Monte Carlo** runs three simulations with independent seeds (geometric
  Brownian motion, a block bootstrap of monthly market returns rescaled to
  the portfolio's expected return and volatility (with at least 120 months of
  market history), and a multivariate simulation), 10-year horizon, annual rebalancing by default. Seeds are fixed
  (`MC_SEED = 42`), so a run is reproducible. Each asset's expected return is
  multiplied by 0.70 and then limited to -2 % to 12 % (defaults). The summary includes the
  average of the worst 5 % of outcomes (CVaR 5 %).

## 10. What this cannot tell you

- Estimates rest on at most ten years of prices, in a period that was not
  typical. Parameters are shrunk and discounted on purpose, but nothing makes
  them forecasts.
- Funds with a proxy-extended history are partly a model of the proxy.
- Look-through uses the latest published holdings, which may lag by weeks, and
  is only as complete as the files it finds.
- Taxes are a flat rate per fund; they are not a tax computation.
