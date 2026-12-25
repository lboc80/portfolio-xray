"""Command-line interface (legacy ``main()``/Colab cell → a terminal command).

``portfolio-xray analyze PORTFOLIO.csv --config CONFIG.yaml`` (CSV, JSON or YAML) runs every
analysis (see ``pipeline.run_analysis``), prints a rich terminal summary and
writes the report (``--format pdf|md|both|none``); ``--json`` dumps the same
numbers as JSON for scripting. ``portfolio-xray holdings`` writes the
look-through (what the funds hold, company by company) as a CSV.
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from portfolio_xray import __version__
from portfolio_xray.config import AppConfig, ConfigError, load_config
from portfolio_xray.config.draft import left_out
from portfolio_xray.diagnostics import Diagnostics
from portfolio_xray.importers import ExportParseError
from portfolio_xray.lookthrough.aggregate import to_export_frame
from portfolio_xray.pipeline import STAGES, PortfolioAnalysis, infer_configuration, run_analysis
from portfolio_xray.portfolio.aggregate import UnknownInstrumentError
from portfolio_xray.report.build import build_document, select_sections
from portfolio_xray.report.i18n import translator_for
from portfolio_xray.report.renderers.markdown import MarkdownOptions, MarkdownRenderer
from portfolio_xray.report.renderers.pdf import PdfRenderer
from portfolio_xray.risk.stress import by_loss

__all__ = ["main"]


@click.group()
@click.version_option(__version__, prog_name="portfolio-xray")
def main() -> None:
    """Broker-agnostic portfolio analysis: allocation, risk, stress, Monte Carlo.

    Not financial advice -- see DISCLAIMER.md.
    """


@main.command()
@click.argument("portfolio_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help=(
        "Optional YAML file overriding what is inferred from the portfolio"
        " (see examples/config.example.yaml in the project repository)."
    ),
)
@click.option(
    "--as-of",
    "as_of_str",
    default=None,
    help="Analysis date (YYYY-MM-DD). Defaults to the portfolio's extraction date, else today.",
)
@click.option(
    "--json",
    "json_path",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write the full results as JSON to this path.",
)
@click.option("--quiet", is_flag=True, help="No progress bar (plain log lines instead).")
@click.option(
    "--format",
    "report_format",
    type=click.Choice(["pdf", "md", "both", "none"]),
    default="pdf",
    show_default=True,
    help="Report to write ('none': the terminal summary only).",
)
@click.option(
    "--out",
    "out_dir",
    default=Path("."),
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for the report files (created if missing).",
)
@click.option(
    "--sections",
    default=None,
    help=(
        "Comma-separated sections to include, by name or number (default: all;"
        " the conclusions are always included)."
    ),
)
@click.option(
    "--language",
    type=click.Choice(["en", "it"]),
    default=None,
    help="Report language (default: the configuration's, else English).",
)
@click.option(
    "--check",
    is_flag=True,
    help="Only show what is inferred from the portfolio file (and what is left out), then stop.",
)
def analyze(
    portfolio_file: Path,
    config_path: Path | None,
    as_of_str: str | None,
    json_path: Path | None,
    quiet: bool,
    report_format: str,
    out_dir: Path,
    sections: str | None,
    language: str | None,
    check: bool,
) -> None:
    """Run every analysis on PORTFOLIO_FILE, print a summary and write the report."""
    console = Console()
    config = _load(console, config_path)
    config = _report_overrides(console, config, sections, language)
    as_of = _parse_as_of(as_of_str)

    if check:
        _check(console, config, portfolio_file)
        return

    try:
        analysis = _run_with_progress(console, config, portfolio_file, as_of, quiet)
    except (UnknownInstrumentError, ExportParseError, ValueError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise SystemExit(1) from exc

    _render(console, analysis)

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(_to_jsonable(analysis), indent=2), encoding="utf-8")
        console.print(f"\n[dim]Full results written to {json_path}[/]")

    if report_format != "none":
        _write_report(console, analysis, config, report_format, out_dir)
    if config.model.lookthrough.save_csv and analysis.lookthrough is not None:
        _write_holdings(console, analysis, out_dir)

    console.print("\n[dim italic]This is not financial advice -- see DISCLAIMER.md.[/]")


@main.command()
@click.argument("portfolio_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional YAML file overriding what is inferred from the portfolio.",
)
@click.option("--as-of", "as_of_str", default=None, help="Analysis date (YYYY-MM-DD).")
@click.option(
    "--out",
    "out_dir",
    default=Path("."),
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for the CSV (created if missing).",
)
@click.option("--quiet", is_flag=True, help="No progress bar (plain log lines instead).")
def holdings(
    portfolio_file: Path,
    config_path: Path | None,
    as_of_str: str | None,
    out_dir: Path,
    quiet: bool,
) -> None:
    """Write what the funds of PORTFOLIO_FILE hold, company by company, as a CSV."""
    console = Console()
    config = _load(console, config_path)
    as_of = _parse_as_of(as_of_str)
    try:
        analysis = _run_with_progress(console, config, portfolio_file, as_of, quiet)
    except (UnknownInstrumentError, ExportParseError, ValueError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise SystemExit(1) from exc
    if analysis.lookthrough is None:
        console.print("[bold red]No look-through available[/] (see the diagnostics below).")
        for d in analysis.diagnostics:
            console.print(f"  [yellow]-[/] {d.message}")
        raise SystemExit(1)
    _write_holdings(console, analysis, out_dir)


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on.")
@click.option("--port", default=8080, show_default=True, help="Port to listen on.")
def web(host: str, port: int) -> None:
    """Start the web page: upload a portfolio file, download the PDF report.

    It has no login, so keep it on your computer (the default address).
    """
    try:
        import uvicorn
    except ImportError as exc:
        Console().print(
            # rich would read an unescaped "[web]" as markup and drop it
            '[bold red]The web page needs its extras:[/] pip install "portfolio-xray\\[web]"'
        )
        raise SystemExit(1) from exc
    uvicorn.run("portfolio_xray.web.app:app", host=host, port=port, workers=1)


def _load(console: Console, config_path: Path | None) -> AppConfig:
    """The configuration file (or the defaults); exits with a message when it is invalid."""
    if config_path is None:
        return AppConfig()
    try:
        loaded = load_config(config_path)
    except ConfigError as exc:
        console.print(f"[bold red]Configuration error:[/] {exc}")
        raise SystemExit(1) from exc
    for d in loaded.diagnostics:
        console.print(f"[dim]{d}[/]")
    return loaded.config


def _report_overrides(
    console: Console, config: AppConfig, sections: str | None, language: str | None
) -> AppConfig:
    """``--sections`` and ``--language`` laid over the configuration's ``report``."""
    update: dict[str, Any] = {}
    if sections is not None:
        update["sections"] = [x.strip() for x in sections.split(",") if x.strip()]
    if language is not None:
        update["language"] = language
    report = config.report.model_copy(update=update)
    try:
        select_sections(report.sections)
    except ValueError as exc:  # fail before the (long) analysis, not after it
        console.print(f"[bold red]Error:[/] {exc}")
        raise SystemExit(1) from exc
    return config.model_copy(update={"report": report})


def _write_report(
    console: Console,
    analysis: PortfolioAnalysis,
    config: AppConfig,
    report_format: str,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    translator = translator_for(config.report)
    document = build_document(analysis, config, translator)
    stem = f"portfolio-analysis_{analysis.as_of.isoformat()}"
    if report_format in ("pdf", "both"):
        path = out_dir / f"{stem}.pdf"
        PdfRenderer(path, translator).render(document)
        console.print(f"\n[green]Report:[/] {path}")
    if report_format in ("md", "both"):
        path = out_dir / f"{stem}.md"
        MarkdownRenderer(path, translator, MarkdownOptions()).render(document)
        console.print(f"\n[green]Report:[/] {path}")


def _write_holdings(console: Console, analysis: PortfolioAnalysis, out_dir: Path) -> None:
    lt = analysis.lookthrough
    assert lt is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"holdings_lookthrough_{analysis.as_of.isoformat()}.csv"
    frame = to_export_frame(lt.companies, lt.rows, analysis.total_value)
    frame.to_csv(path, index=False)
    console.print(f"\n[green]Look-through:[/] {path}")


def _check(console: Console, config: AppConfig, portfolio_file: Path) -> None:
    """Show the configuration inferred for the portfolio file, without analysing it."""
    diagnostics = Diagnostics()
    try:
        raw, completed = infer_configuration(config, portfolio_file, diagnostics)
    except (ExportParseError, ValueError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise SystemExit(1) from exc

    table = Table(title="Inferred configuration")
    table.add_column("ISIN")
    table.add_column("Name")
    table.add_column("Ticker")
    table.add_column("Bounds", justify="right")
    table.add_column("Cash-like")
    names = {p.isin: p.name for p in raw.positions}
    for isin, inst in completed.instruments.items():
        bounds = f"{inst.bounds[0]:.1%}-{inst.bounds[1]:.1%}" if inst.bounds else "derived"
        table.add_row(
            isin, names.get(isin, ""), inst.ticker or "-", bounds, "yes" if inst.cash_like else ""
        )
    console.print(table)
    skipped = left_out(diagnostics)
    if skipped:
        console.print("\n[yellow]Left out of the analysis:[/]")
        for d in skipped:
            console.print(f"  [yellow]-[/] {d.message}")
    console.print("[dim]Nothing was analysed. Override any value in a YAML (--config).[/]")


def _parse_as_of(text: str | None) -> date | None:
    """``--as-of`` as a date; a malformed value is a usage error, not a traceback."""
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise click.BadParameter(
            f"{text!r} is not a date in the form YYYY-MM-DD", param_hint="'--as-of'"
        ) from None


def _run_with_progress(
    console: Console, config: AppConfig, portfolio_file: Path, as_of: date | None, quiet: bool
) -> PortfolioAnalysis:
    if quiet:

        def log(stage: str) -> None:
            console.print(f"[dim]-[/] {stage}")

        return run_analysis(config, portfolio_file, as_of, progress=log)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task(STAGES[0], total=len(STAGES))

        def report(stage: str) -> None:
            bar.update(task, description=stage, advance=1)

        return run_analysis(config, portfolio_file, as_of, progress=report)


# ------------------------------------------------------------------ rendering
def _render(console: Console, a: PortfolioAnalysis) -> None:
    console.print(
        Panel.fit(
            f"[bold]{a.total_value:,.2f}[/] EUR  •  {len(a.tickers)} funds"
            f"  •  {len(a.bonds)} bonds  •  as of {a.as_of}",
            title="Portfolio",
        )
    )

    weights = Table(title="Allocation: current vs. optimised", show_lines=False)
    weights.add_column("Ticker")
    weights.add_column("Current", justify="right")
    weights.add_column("Mean-Variance", justify="right")
    weights.add_column("Black-Litterman", justify="right")
    equity_total = sum(a.values.values())
    for t in a.tickers:
        current = a.values[t] / equity_total if equity_total else 0.0
        weights.add_row(
            t,
            f"{current:.1%}",
            f"{a.mean_variance.weights.get(t, 0.0):.1%}",
            f"{a.black_litterman.weights.get(t, 0.0):.1%}",
        )
    console.print(weights)

    perf = Table(title="Expected performance (sleeve + fixed income blend)")
    perf.add_column("")
    perf.add_column("Return", justify="right")
    perf.add_column("Volatility", justify="right")
    perf.add_column("Sharpe", justify="right")
    perf.add_row(
        "Mean-Variance",
        f"{a.mean_variance_blend.expected_return:.2%}",
        f"{a.mean_variance_blend.expected_vol:.2%}",
        f"{a.mean_variance_blend.sharpe:.2f}",
    )
    perf.add_row(
        "Black-Litterman",
        f"{a.black_litterman_blend.expected_return:.2%}",
        f"{a.black_litterman_blend.expected_vol:.2%}",
        f"{a.black_litterman_blend.sharpe:.2f}",
    )
    console.print(perf)

    risk = Table(title="Risk decomposition (top contributors)")
    risk.add_column("Ticker")
    risk.add_column("Capital", justify="right")
    risk.add_column("Risk", justify="right")
    risk.add_column("Ratio", justify="right")
    for _, row in a.risk_decomposition.head(8).iterrows():
        risk.add_row(
            str(row["Ticker"]),
            f"{row['Weight']:.1%}",
            f"{row['Risk_share']:.1%}",
            f"{row['Ratio']:.2f}",
        )
    console.print(risk)
    enb = a.diversification["enb"]
    n_asset = a.diversification["n_asset"]
    console.print(
        f"[dim]Portfolio volatility (equity): {a.portfolio_vol:.2%}  •  "
        f"Effective Number of Bets: {enb:.1f}/{n_asset:.0f}  •  "
        f"With fixed income: {a.bond_effect.total_vol:.2%}[/]"
    )

    stress = Table(title="Stress test")
    stress.add_column("Scenario")
    stress.add_column("Type")
    stress.add_column("Loss", justify="right")
    stress.add_column("Value after", justify="right")
    for r in by_loss(a.stress.historical + a.stress.parametric):
        loss = "n/a" if r.loss_pct is None else f"{r.loss_pct:+.1%}"
        after = "n/a" if r.value_after is None else f"{r.value_after:,.0f}"
        stress.add_row(r.name, r.kind, loss, after)
    console.print(stress)

    mc = Table(title="Monte Carlo (10 years, multivariate)")
    mc.add_column("Percentile")
    mc.add_column("Value", justify="right")
    summary = a.monte_carlo.summaries.get("multivariate")
    if summary is not None:
        for p in (5, 25, 50, 75, 95):
            mc.add_row(f"P{p}", f"{summary.percentiles[p]:,.0f}")
        console.print(mc)
        console.print(
            f"[dim]Median CAGR: {summary.cagr:.1%}  •  "
            f"Probability of ending below contributed capital: {summary.prob_below_capital:.0%}[/]"
        )

    currency = Table(title="Currency exposure")
    currency.add_column("Currency")
    currency.add_column("Share", justify="right")
    for ccy, value in sorted(a.currency_exposure.items(), key=lambda kv: -kv[1]):
        currency.add_row(ccy, f"{value / a.total_value:.1%}")
    console.print(currency)

    if a.factor_beta:
        factors = Table(title="Factor exposure")
        factors.add_column("Factor")
        factors.add_column("Beta", justify="right")
        for name, beta in a.factor_beta.items():
            factors.add_row(name, f"{beta:+.2f}")
        console.print(factors)

    frontier = Table(title="Efficient frontier")
    frontier.add_column("")
    frontier.add_column("Return", justify="right")
    frontier.add_column("Volatility", justify="right")
    frontier.add_column("Sharpe", justify="right")
    ret, vol, sharpe = a.frontier.current
    frontier.add_row("Current", f"{ret:.2%}", f"{vol:.2%}", f"{sharpe:.2f}")
    if (point := a.frontier.points.max_sharpe) is not None:
        frontier.add_row(
            "Max Sharpe", f"{point.ret:.2%}", f"{point.vol:.2%}", f"{point.sharpe:.2f}"
        )
    if (point := a.frontier.points.min_vol) is not None:
        frontier.add_row(
            "Min Volatility", f"{point.ret:.2%}", f"{point.vol:.2%}", f"{point.sharpe:.2f}"
        )
    console.print(frontier)

    inferred = [d for d in a.diagnostics if d.code in ("instrument_inferred", "ticker_resolved")]
    if inferred:
        console.print("\n[bold]Inferred from the portfolio file (override in the YAML):[/]")
        for d in inferred:
            console.print(f"  [dim]-[/] {d.message}")

    warnings = [d for d in a.diagnostics if d.severity == "warning"]
    if warnings:
        console.print(f"\n[yellow]{len(warnings)} warning(s):[/]")
        for d in warnings[:10]:
            console.print(f"  [yellow]-[/] {d.message}")
        if len(warnings) > 10:
            console.print(f"  [dim]... and {len(warnings) - 10} more[/]")


# ------------------------------------------------------------------ JSON export
def _to_jsonable(a: PortfolioAnalysis) -> dict[str, object]:
    return {
        "as_of": a.as_of.isoformat(),
        "total_value": a.total_value,
        "left_out_value": a.left_out_value,
        "tickers": a.tickers,
        "values": a.values,
        "mean_variance": {
            "weights": a.mean_variance.weights,
            "expected_return": a.mean_variance.expected_return,
            "expected_vol": a.mean_variance.expected_vol,
            "sharpe": a.mean_variance.sharpe,
            "method": a.mean_variance.method,
        },
        "black_litterman": {
            "weights": a.black_litterman.weights,
            "expected_return": a.black_litterman.expected_return,
            "expected_vol": a.black_litterman.expected_vol,
            "sharpe": a.black_litterman.sharpe,
            "method": a.black_litterman.method,
        },
        "portfolio_vol": a.portfolio_vol,
        "diversification": a.diversification,
        "stress": [
            {"name": r.name, "kind": r.kind, "loss_pct": r.loss_pct, "value_after": r.value_after}
            for r in a.stress.historical + a.stress.parametric
        ],
        "monte_carlo": {
            method: {"percentiles": s.percentiles, "cagr": s.cagr, "cvar5": s.cvar5}
            for method, s in a.monte_carlo.summaries.items()
        },
        "currency_exposure": a.currency_exposure,
        "factor_beta": a.factor_beta,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
