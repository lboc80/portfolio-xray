# portfolio-analyzer

Broker-agnostic portfolio analysis suite: mean-variance and Black-Litterman
allocation, fixed-income yield and duration, risk decomposition, stress tests,
Monte Carlo projections, currency and factor exposure, ETF look-through with
overlap analysis, and a single PDF report.

**Status: under construction.** The engine and CLI are usable today; the PDF
report is not built yet (a rich terminal summary and `--json` stand in for
it). The engine is being ported from a verified single-file script; see
`ARCHITECTURE.md`, `PROGRESS.md` and `NOTES.md`.

## Quick start

```bash
pip install .
portfolio-analyzer analyze my_portfolio.csv --config my_config.yaml
```

`my_portfolio.csv` is a broker export (Directa's `P_TOTALE` layout is
supported out of the box; any other CSV can be read via a
`portfolio.generic_csv` column mapping in the config). `my_config.yaml`
describes your instruments, bonds, views and model parameters — see
`examples/config.example.yaml` for a complete, commented reference, and
`examples/example_portfolio.csv` for the export layout. Every ticker, ISIN,
bound and scenario comes from this file; nothing is hard-coded in the engine.

Try it immediately with the bundled example (fetches real prices):

```bash
portfolio-analyzer analyze examples/example_portfolio.csv \
  --config examples/config.example.yaml
```

Useful flags: `--as-of YYYY-MM-DD` (default: the portfolio's extraction
date), `--json out.json` (write the full results alongside the terminal
summary), `--quiet` (plain log lines instead of a progress bar, for
non-interactive logs).

### Docker

```bash
docker build -t portfolio-analyzer .
docker run --rm portfolio-analyzer analyze examples/example_portfolio.csv \
  --config examples/config.example.yaml
```

Against your own files, mount them read-only and mount an output directory
for `--json`:

```bash
docker run --rm \
  -v "$PWD/my_portfolio.csv:/data/portfolio.csv:ro" \
  -v "$PWD/my_config.yaml:/data/config.yaml:ro" \
  -v "$PWD/out:/out" \
  portfolio-analyzer analyze /data/portfolio.csv --config /data/config.yaml \
    --json /out/result.json
```

See `DISCLAIMER.md`: this is not financial advice.
