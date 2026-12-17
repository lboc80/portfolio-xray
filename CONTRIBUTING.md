# Contributing

Thanks for looking. A few things keep the project easy to work on.

## Set up

Python 3.12 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## The checks

Run these before sending a change; all three must pass:

```bash
ruff format src tests && ruff check src tests
mypy src
pytest -m "not slow" --cov
```

The full suite takes about a minute; add `-n 4 --dist loadfile` to run it in
parallel. `--cov` also checks that line coverage stays
at or above 80 %.

## Tests never use the network

`pytest-socket` blocks every socket. Prices, holdings and rates come from the
fakes in `portfolio_xray.testing` and from the reference scenario
(`tests/fixtures/`). A test that needs data from a new source adds a fake for
it; it does not call the real service.

The numerical engine is regression-tested against a reference run
(`tests/fixtures/reference.json`): a change that moves a number must say why,
and the reference is regenerated deliberately, not to make a test pass.

## Never commit personal data

The repository must not contain a real portfolio: no real positions, amounts,
account data or personal details, in code, tests, fixtures, examples or
documents. Use fictitious values (for example the ISIN `IE0000000009`) in new
tests and examples. `tests/test_no_personal_data.py` guards this; extend its
list rather than working around it.

## Layout

```
src/portfolio_xray/
  importers/     broker exports -> positions
  portfolio/     classification, weights, bounds
  instruments/   ISIN to ticker (OpenFIGI), bond terms (Borsa Italiana)
  prices/        price sources, history, proxies
  fixed_income/  bond cash flows, yield, duration
  models/        mean-variance, Black-Litterman, Monte Carlo, stress, frontier
  risk/          risk decomposition, drawdown, currency and factor exposure
  lookthrough/   fund holdings, aggregation, overlap
  pipeline.py    runs everything and returns a PortfolioAnalysis
  report/        document model, sections, charts, rules, PDF and Markdown renderers
  cli.py         the command line
  web/           the local web page (FastAPI; the CSS is built from web/ at the root)
```

The report is built in two steps: `report/sections.py` turns the analysis into
a format-neutral document (`report/model.py`), and a renderer writes it as PDF
or Markdown. A new output format is a new renderer; a new section is a function
registered in `report/build.py`.

## Style

- Code, comments, docstrings and names are in English. Report labels live in
  `report/locales/<language>.yaml`; a label added to one language is added to
  the other (a test checks they match).
- Lines up to 100 characters, formatted with `ruff format`; type hints on
  public functions (`mypy` is strict).
- Configuration is data: a ticker, bound, proxy or scenario belongs in the
  YAML, not in the code.

## A new language

Copy `src/portfolio_xray/report/locales/en.yaml` to `<code>.yaml`,
translate the values (quote a value that contains `: `), add the code to
`ReportConfig.language` in `config/models.py`, and the parity test will tell
you what is missing.
