"""Smoke test of the CLI, run under the reference-scenario fakes (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from portfolio_analyzer.cli import main
from portfolio_analyzer.testing.fakes import activate
from portfolio_analyzer.testing.scenario import reference_scenario


def test_analyze_command_runs_end_to_end(
    examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # the holdings cache is written relative to the cwd
    scenario = reference_scenario()
    runner = CliRunner()
    json_out = tmp_path / "result.json"
    with activate(scenario.yahoo, scenario.http):
        result = runner.invoke(
            main,
            [
                "analyze",
                str(examples_dir / "example_portfolio.csv"),
                "--config",
                str(examples_dir / "config.example.yaml"),
                "--as-of",
                str(scenario.as_of),
                "--json",
                str(json_out),
                "--quiet",
            ],
        )
    assert result.exit_code == 0, result.output
    assert "Portfolio" in result.output
    assert "Mean-Variance" in result.output or "Allocation" in result.output
    assert "EUNL.DE" in result.output
    assert "Stress test" in result.output
    assert "not financial advice" in result.output.lower()
    assert json_out.exists()
    body = json_out.read_text(encoding="utf-8")
    assert "mean_variance" in body and "black_litterman" in body


def test_analyze_reports_bad_config(examples_dir: Path, tmp_path: Path) -> None:
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("instruments:\n  IE00B4L5Y983:\n    bounds: [0.9, 0.1]\n")
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["analyze", str(examples_dir / "example_portfolio.csv"), "--config", str(bad_config)],
    )
    assert result.exit_code == 1
    assert "Configuration error" in result.output


def test_version() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "portfolio-analyzer" in result.output
