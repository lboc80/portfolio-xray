# <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lboc80/portfolio-xray/master/logo/logo-dark.svg"><img src="https://raw.githubusercontent.com/lboc80/portfolio-xray/master/logo/logo-light.svg" alt="portfolio-xray" width="420"></picture>

[![CI](https://github.com/lboc80/portfolio-xray/actions/workflows/ci.yml/badge.svg)](https://github.com/lboc80/portfolio-xray/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/lboc80/portfolio-xray/graph/badge.svg)](https://codecov.io/gh/lboc80/portfolio-xray)
[![PyPI](https://img.shields.io/pypi/v/portfolio-xray)](https://pypi.org/project/portfolio-xray/)
[![Python](https://img.shields.io/pypi/pyversions/portfolio-xray)](https://pypi.org/project/portfolio-xray/)
[![Docker Hub](https://img.shields.io/docker/v/lboc80/portfolio-xray?sort=semver&label=docker)](https://hub.docker.com/r/lboc80/portfolio-xray)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](https://github.com/lboc80/portfolio-xray/blob/master/LICENSE)

Broker-agnostic portfolio analysis. Give it your positions as a CSV, JSON or
YAML file and it writes a PDF (and optionally a Markdown) report with:

- **Allocation**: mean-variance and Black-Litterman optimal weights, blended
  with the fixed-income part (yield, duration), optionally net of capital-gains tax.
- **Risk**: contribution of each position to volatility, drawdowns, rolling windows.
- **Stress tests**: real historical replays and hypothetical scenarios.
- **Monte Carlo**: GBM, block bootstrap and multivariate projections, tail risk.
- **Exposure**: currency and factor betas.
- **Look-through**: what the ETFs actually hold (companies, countries, sectors),
  concentration, and how much your funds overlap.
- **Efficient frontier** with the capital market line and what-if scenarios.
- **Conclusions**: a rule-based reading of all the numbers (strengths, issues, notes).

The report is available in English and Italian. Every ticker, ISIN, bound,
proxy and scenario comes from your configuration or is inferred from the
portfolio file; nothing about a specific portfolio is hard-coded.

> Not financial advice, see [DISCLAIMER.md](https://github.com/lboc80/portfolio-xray/blob/master/DISCLAIMER.md). The numbers are
> statistical estimates on historical data and on your own assumptions.

## What it looks like

Pages of the report generated from the bundled example (a synthetic
portfolio, on simulated prices):

| | | |
|---|---|---|
| ![Cover](https://raw.githubusercontent.com/lboc80/portfolio-xray/master/examples/report-cover.png) | ![Allocation](https://raw.githubusercontent.com/lboc80/portfolio-xray/master/examples/report-allocation.png) | ![Risk](https://raw.githubusercontent.com/lboc80/portfolio-xray/master/examples/report-risk.png) |
| ![Efficient frontier](https://raw.githubusercontent.com/lboc80/portfolio-xray/master/examples/report-frontier.png) | ![Conclusions](https://raw.githubusercontent.com/lboc80/portfolio-xray/master/examples/report-conclusions.png) | |

## Install

Python 3.12 or later.

```bash
pip install portfolio-xray            # the command line
pip install "portfolio-xray[web]"     # also the local web page
pip install "portfolio-xray[excel]"   # also the fund holdings published in Excel
```

The `excel` extra reads the holdings of the funds whose issuer publishes them as an Excel file:
the Xtrackers and SPDR sources of the configuration, and any `.xlsx` or `.xls` file you put in
`holdings/` (the `holdings_dir` folder). Without it those files cannot be opened: the fund falls
back to the next source in its list, or is left out of the look-through with a warning. The Docker
image already includes it.

From a clone of the [repository](https://github.com/lboc80/portfolio-xray):
`pip install .`

## Use

```bash
portfolio-xray analyze my_portfolio.csv --config my_config.yaml
```

This prints a summary in the terminal and writes
`portfolio-analysis_<date>.pdf` in the current folder.

`my_portfolio.csv` holds your positions in the [input format](#input-format)
below; a `.json` or `.yaml` file works the same way.

The configuration is optional. Without it, the tool infers tickers (through
OpenFIGI), bounds, cash-like funds and currency exposure from the portfolio, and
tells you what it inferred (`--check` shows that and stops). A YAML file
overrides any of it; see [examples/config.example.yaml](https://github.com/lboc80/portfolio-xray/blob/master/examples/config.example.yaml)
for a complete, commented reference.

### Input format

One format, written as CSV, JSON or YAML (told apart by the file extension).
The CSV is `;`-separated, with a dot as decimal mark and no thousands separator:

```text
portfolio nr 3
2026-12-21T10:30:00Z
instrument;ticker;isin;price;change_pct;quantity;load_value;market_value;unrealized_pl;unrealized_pl_pct;daily_pl;avg_cost;bid;ask;currency
ISHARES CORE MSCI WORLD UCITS ETF USD ACC;EUNL;IE00B4L5Y983;98.42;0.35;520;43732;51178.4;7446.4;17.03;179.12;84.1;98.41;98.43;EUR
BTP VALORE SC GIU27 EUR CUM;;IT0005547408;101.35;;8000;8000;8108;;;;100;;;EUR
CASH;;;;;;;2603.1;;;;;;;EUR
```

- Line 1, optional: a label, shown under the title of the report.
- Line 2: the extraction time, ISO 8601 in UTC.
- Line 3: the header. Columns are matched by name, in any order.
  `ticker`, `change_pct`, `unrealized_pl`, `unrealized_pl_pct`, `daily_pl`, `bid`
  and `ask` may be left out; the others must be there.
- One row per position. `isin`, `quantity` (above zero) and `avg_cost` must be
  filled in. An empty `price` or `market_value` means "value it from market prices";
  `instrument` defaults to the ISIN and `currency` to EUR. For a bond, the
  quantity is the nominal and the prices are per 100.
- The cash, if any: a row with `instrument` set to `CASH`, no ISIN and the amount
  in `market_value`.

JSON and YAML use the same names, with the label, the time and the cash at the top:

```yaml
label: portfolio nr 3            # optional
extracted_at: '2026-12-21T10:30:00Z'
cash: 2603.1                     # optional
positions:
  - instrument: ISHARES CORE MSCI WORLD UCITS ETF USD ACC
    ticker: EUNL
    isin: IE00B4L5Y983
    price: 98.42
    quantity: 520
    load_value: 43732
    market_value: 51178.4
    avg_cost: 84.1
    currency: EUR
```

The same synthetic portfolio is in [CSV](https://github.com/lboc80/portfolio-xray/blob/master/examples/example_portfolio.csv),
[JSON](https://github.com/lboc80/portfolio-xray/blob/master/examples/example_portfolio.json) and
[YAML](https://github.com/lboc80/portfolio-xray/blob/master/examples/example_portfolio.yaml).

Bonds, government or corporate, need no configuration. Their coupon, maturity
and coupon frequency come from Borsa Italiana when the bond trades on MOT or
EuroTLX, else from OpenFIGI; the nominal held comes from the portfolio file. Rising
coupons, loyalty premiums, inflation indexation and currency risk are not
modelled, and the report says so for each bond concerned. A floating-rate bond
listed on Borsa Italiana is modelled at today's rate, with a duration of one
coupon period; other floating-rate bonds and perpetual ones are left out. A
`bonds:` entry gives the exact terms.

### What it can analyse

It is built for **ETFs**. Prices come from justETF and Yahoo Finance, which
cover what trades on an exchange.

**Most mutual funds cannot be analysed.** Their company publishes a value every
day, but neither source carries its history, Borsa Italiana's fund pages give
recent values only, and the program cannot read prices from a file of your own.
A mutual fund that does have prices is analysed, but usually without holdings for
the look-through and, unless you configure `currency_exposure`, as if it were all
in its quote currency. Bonds do not need a price history (see above).

A fund with no usable price history (fewer than 30 daily prices, and no proxy
with data) is **left out**, as is a line that cannot be identified. The report
names each one with its value and weight, and every figure is about the rest.
To include a fund, give it another `ticker:`, `ticker_alternatives:` or a
`proxy:` under `instruments:`; with a proxy its figures are the index's, not
the fund's. In a configuration of your own, a line that cannot be identified
still stops the run unless you set `portfolio.unknown_isin: warn`.

Try it with the example in the repository, a synthetic portfolio: download
[example_portfolio.csv](https://github.com/lboc80/portfolio-xray/blob/master/examples/example_portfolio.csv) and
[config.example.yaml](https://github.com/lboc80/portfolio-xray/blob/master/examples/config.example.yaml), then run
(it downloads real prices and holdings):

```bash
portfolio-xray analyze example_portfolio.csv --config config.example.yaml
```

### Options of `analyze`

| Option | Meaning |
|---|---|
| `--format pdf\|md\|both\|none` | Report to write (default `pdf`; `none` for the terminal summary only). |
| `--out DIR` | Folder for the report files (default: the current folder). |
| `--sections a,b,3` | Only these sections, by name or number. The conclusions are always included. |
| `--language en\|it` | Report language (default: the configuration's `report.language`, else English). |
| `--as-of YYYY-MM-DD` | Analysis date (default: the extraction date of the portfolio file). |
| `--json FILE` | Also write the full results as JSON. |
| `--check` | Show what is inferred from the portfolio and stop. |
| `--quiet` | Plain log lines instead of a progress bar. |

Sections, in report order: `black-litterman`, `monte-carlo`, `stress`, `risk`,
`currency`, `factors`, `concentration`, `frontier`, `conclusions`.

The Markdown report is a twin of the PDF: tables you can paste anywhere,
Mermaid diagrams where a chart allows it (GitHub, Obsidian, VS Code) and the
charts as PNG files in a `_charts` folder next to it.

### Look-through as a CSV

```bash
portfolio-xray holdings my_portfolio.csv --config my_config.yaml --out out/
```

writes what your funds hold, company by company, to
`holdings_lookthrough_<date>.csv`.

### Docker

The image `lboc80/portfolio-xray` holds the command line and the web page
(Linux, `amd64` and `arm64`). Try it on the bundled example:

```bash
docker run --rm -v "$PWD/out:/out" lboc80/portfolio-xray analyze examples/example_portfolio.csv \
  --config examples/config.example.yaml --out /out
```

On your own files, mount them read-only and mount an output folder:

```bash
docker run --rm \
  -v "$PWD/my_portfolio.csv:/data/portfolio.csv:ro" \
  -v "$PWD/my_config.yaml:/data/config.yaml:ro" \
  -v "$PWD/out:/out" \
  lboc80/portfolio-xray analyze /data/portfolio.csv --config /data/config.yaml --out /out
```

The web page, reachable from your computer only:

```bash
docker run --rm -p 127.0.0.1:8080:8080 lboc80/portfolio-xray web --host 0.0.0.0
```

To build the image yourself, run `docker build -t portfolio-xray .` in a clone
of the repository.

### Web interface

A small local page to upload the portfolio file, or to type the positions one row at a time
(ISIN, quantity and average cost; the name is optional, the value comes from market prices), and download the same PDF report:

```bash
pip install "portfolio-xray[web]"
portfolio-xray web
```

Then open <http://localhost:8080> (`--port` changes it). Without `PA_JOBS_DIR`, uploads and reports
go to a temporary folder that is removed when the server stops. The uploaded file is deleted as
soon as the analysis ends, and the report `PA_REPORT_MINUTES` minutes later (30 by default). With Docker, see above or run
`docker compose up --build` from a clone. The page has no login: keep it on your computer.

What a visitor can ask of the server is bounded: a portfolio file up to 1 MiB, a configuration up
to 256 KiB, `PA_MAX_JOBS` analyses waiting or running at once (4 by default; past that the page
answers 503), and the Monte Carlo and frontier sizes an uploaded configuration may set. An uploaded
configuration's file paths and API-key variable are replaced by the server's own.

The page uses [DaisyUI](https://daisyui.com), compiled into
`src/portfolio_xray/web/static/app.css` so that nothing is loaded from the
internet. After changing a template, rebuild it with Node 20 or later:
`cd web && npm install && npm run build:css`.

## Method in short

- Expected returns are shrunk towards a long-term anchor; covariance uses
  Ledoit-Wolf shrinkage on weekly returns. Fixed income is kept outside the
  covariance and blended in by its yield and duration.
- The optimisers respect per-fund bounds; the risk-free rate is a single
  value across the whole analysis.
- Funds with a short history are extended with a long-history proxy index
  that you can name in the configuration.
- Overlap between funds is measured company by company, as the smaller of the
  two amounts held, so that it can be read as euro in common.

The choices and their caveats are described in [docs/METHOD.md](https://github.com/lboc80/portfolio-xray/blob/master/docs/METHOD.md).

## Data sources and their terms

The tool does not ship any market data. When you run it, it asks:

- **Yahoo Finance** (through `yfinance`) for prices;
- **OpenFIGI** to resolve ISINs to tickers (optional, an API key is read from
  the environment variable named in the configuration);
- **Borsa Italiana's public pages** for the terms of the bonds it lists (turn it
  off with `sources.borsa_italiana.enabled: false`);
- **ETF issuers' public pages** (iShares, Xtrackers, SPDR, and others),
  **justETF**, **etfcompare.eu** and the **ECB** data portal, for holdings,
  fund facts and rates.

These are third-party services with their own terms of use, which may restrict
automated access or reuse of the data. Check them before you run the tool, keep
the request rate polite (the tool spaces requests and caches what it
downloads), and do not redistribute the downloaded data. You can avoid any
issuer by supplying the holdings as files in the `holdings_dir` folder. The
test suite never contacts the network.

Your portfolio file and configuration stay on your machine; only the
identifiers of your funds and bonds (ISINs, tickers) are sent to the services
above.

## Development

See [CONTRIBUTING.md](https://github.com/lboc80/portfolio-xray/blob/master/CONTRIBUTING.md).

## License

GNU Affero General Public License v3, see [LICENSE](https://github.com/lboc80/portfolio-xray/blob/master/LICENSE).
