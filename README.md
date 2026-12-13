# portfolio-analyzer

Broker-agnostic portfolio analysis. Give it the export of your broker account
and it writes a PDF (and optionally a Markdown) report with:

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
export; nothing about a specific portfolio is hard-coded.

> Not financial advice, see [DISCLAIMER.md](DISCLAIMER.md). The numbers are
> statistical estimates on historical data and on your own assumptions.

## What it looks like

Pages of the report generated from the bundled example (a synthetic
portfolio, on simulated prices):

| | | |
|---|---|---|
| ![Cover](examples/report-cover.png) | ![Allocation](examples/report-allocation.png) | ![Risk](examples/report-risk.png) |
| ![Efficient frontier](examples/report-frontier.png) | ![Conclusions](examples/report-conclusions.png) | |

## Install

Python 3.12 or later.

```bash
pip install .
```

## Use

```bash
portfolio-analyzer analyze my_portfolio.csv --config my_config.yaml
```

This prints a summary in the terminal and writes
`portfolio-analysis_<date>.pdf` in the current folder.

`my_portfolio.csv` is a broker export. Directa's `P_TOTALE` layout is
supported out of the box; any other CSV can be read with a
`portfolio.generic_csv` column mapping in the configuration.

The configuration is optional. Without it, the tool infers tickers (through
OpenFIGI), bounds, cash-like funds and currency exposure from the export, and
tells you what it inferred (`--check` shows that and stops). A YAML file
overrides any of it; see [examples/config.example.yaml](examples/config.example.yaml)
for a complete, commented reference and
[examples/example_portfolio.csv](examples/example_portfolio.csv) for the
export layout.

Bonds, government or corporate, are recognised through OpenFIGI, which gives
their coupon and maturity; the nominal held comes from the export. Rising
coupons, loyalty premiums, inflation indexation and currency risk are not
modelled, and the report says so for each bond concerned. Floating-rate and
perpetual bonds are left out. A `bonds:` entry gives the exact terms.

### What it can analyse

It is built for **ETFs**. Prices come from justETF and Yahoo Finance, which
cover what trades on an exchange; most mutual funds are not there, even though
the fund company publishes their value every day. A mutual fund that does have
prices is analysed, but usually without holdings for the look-through and, unless
you configure `currency_exposure`, as if it were all in its quote currency.
Bonds do not need a price history (see above).

A fund with no usable price history (fewer than 30 daily prices, and no proxy
with data) is **left out**, as is a line that cannot be identified. The report
names each one with its value and weight, and every figure is about the rest.
To include a fund, give it another `ticker:`, `ticker_alternatives:` or a
`proxy:` under `instruments:`; with a proxy its figures are the index's, not
the fund's. In a configuration of your own, a line that cannot be identified
still stops the run unless you set `portfolio.unknown_isin: warn`.

Try it with the bundled example (it downloads real prices and holdings):

```bash
portfolio-analyzer analyze examples/example_portfolio.csv \
  --config examples/config.example.yaml
```

### Options of `analyze`

| Option | Meaning |
|---|---|
| `--format pdf\|md\|both\|none` | Report to write (default `pdf`; `none` for the terminal summary only). |
| `--out DIR` | Folder for the report files (default: the current folder). |
| `--sections a,b,3` | Only these sections, by name or number. The conclusions are always included. |
| `--language en\|it` | Report language (default: the configuration's `report.language`, else English). |
| `--as-of YYYY-MM-DD` | Analysis date (default: the export's extraction date, else today). |
| `--json FILE` | Also write the full results as JSON. |
| `--check` | Show what is inferred from the export and stop. |
| `--quiet` | Plain log lines instead of a progress bar. |

Sections, in report order: `black-litterman`, `monte-carlo`, `stress`, `risk`,
`currency`, `factors`, `concentration`, `frontier`, `conclusions`.

The Markdown report is a twin of the PDF: tables you can paste anywhere,
Mermaid diagrams where a chart allows it (GitHub, Obsidian, VS Code) and the
charts as PNG files in a `_charts` folder next to it.

### Look-through as a CSV

```bash
portfolio-analyzer holdings my_portfolio.csv --config my_config.yaml --out out/
```

writes what your funds hold, company by company, to
`holdings_lookthrough_<date>.csv`.

### Docker

```bash
docker build -t portfolio-analyzer .
docker run --rm -v "$PWD/out:/out" portfolio-analyzer analyze examples/example_portfolio.csv \
  --config examples/config.example.yaml --out /out
```

On your own files, mount them read-only and mount an output folder:

```bash
docker run --rm \
  -v "$PWD/my_portfolio.csv:/data/portfolio.csv:ro" \
  -v "$PWD/my_config.yaml:/data/config.yaml:ro" \
  -v "$PWD/out:/out" \
  portfolio-analyzer analyze /data/portfolio.csv --config /data/config.yaml --out /out
```

### Web interface

A small local page to upload the export and download the same PDF report:

```bash
pip install -e ".[web]"
uvicorn main:app --app-dir web --port 8080
```

Then open <http://localhost:8080>. Without `PA_JOBS_DIR`, uploads and reports
go to a temporary folder that is removed when the server stops. With Docker:
`docker compose up --build`. The page has no login: keep it on your computer.

The page uses [DaisyUI](https://daisyui.com), compiled into `web/static/app.css`
so that nothing is loaded from the internet. After changing a template, rebuild
it with Node 20 or later: `cd web && npm install && npm run build:css`.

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

The choices and their caveats are described in [docs/METHOD.md](docs/METHOD.md).

## Data sources and their terms

The tool does not ship any market data. When you run it, it asks:

- **Yahoo Finance** (through `yfinance`) for prices;
- **OpenFIGI** to resolve ISINs to tickers (optional, an API key is read from
  the environment variable named in the configuration);
- **ETF issuers' public pages** (iShares, Xtrackers, SPDR, and others),
  **justETF**, **etfcompare.eu** and the **ECB** data portal, for holdings,
  fund facts and rates.

These are third-party services with their own terms of use, which may restrict
automated access or reuse of the data. Check them before you run the tool, keep
the request rate polite (the tool spaces requests and caches what it
downloads), and do not redistribute the downloaded data. You can avoid any
issuer by supplying the holdings as files in the `holdings_dir` folder. The
test suite never contacts the network.

Your portfolio file and configuration stay on your machine; only fund
identifiers (ISINs, tickers) are sent to the services above.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

GNU Affero General Public License v3, see [LICENSE](LICENSE).
