"""Smoke test of the CLI, run under the reference-scenario fakes (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from portfolio_xray.cli import main
from portfolio_xray.testing.fakes import activate
from portfolio_xray.testing.scenario import reference_scenario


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
                "--format",
                "both",
                "--out",
                str(tmp_path / "out"),
                "--language",
                "it",
                "--quiet",
            ],
        )
    assert result.exit_code == 0, result.output
    stem = f"portfolio-analysis_{scenario.as_of.isoformat()}"
    pdf, md = tmp_path / "out" / f"{stem}.pdf", tmp_path / "out" / f"{stem}.md"
    assert pdf.read_bytes().startswith(b"%PDF")
    assert "Conclusioni" in md.read_text(encoding="utf-8")
    assert (tmp_path / "out" / f"{stem}_charts").is_dir()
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
    assert "portfolio-xray" in result.output


def test_web_starts_the_page_on_this_computer(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    result = CliRunner().invoke(main, ["web", "--port", "9000"])
    assert result.exit_code == 0, result.output
    assert calls == [
        ("portfolio_xray.web.app:app", {"host": "127.0.0.1", "port": 9000, "workers": 1})
    ]


def test_web_without_its_extras_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)  # makes the import fail
    result = CliRunner().invoke(main, ["web"])
    assert result.exit_code == 1
    assert 'pip install "portfolio-xray[web]"' in " ".join(result.output.split())


def test_sections_choose_what_the_report_holds(
    examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        result = CliRunner().invoke(
            main,
            [
                "analyze",
                str(examples_dir / "example_portfolio.csv"),
                "--config",
                str(examples_dir / "config.example.yaml"),
                "--as-of",
                str(scenario.as_of),
                "--format",
                "md",
                "--sections",
                "currency,6",
                "--quiet",
            ],
        )
    assert result.exit_code == 0, result.output
    text = next(tmp_path.glob("portfolio-analysis_*.md")).read_text(encoding="utf-8")
    assert "Currency exposure" in text and "Factor exposure" in text and "Conclusions" in text
    assert "Stress test" not in text
    assert not list(tmp_path.glob("*.pdf"))


def test_an_unknown_section_fails_before_the_analysis(examples_dir: Path) -> None:
    # no price source is faked: reaching the analysis would fail differently
    result = CliRunner().invoke(
        main,
        ["analyze", str(examples_dir / "example_portfolio.csv"), "--sections", "nonsense"],
    )
    assert result.exit_code == 1
    assert "unknown section" in result.output


def test_holdings_writes_the_look_through_csv(
    examples_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        result = CliRunner().invoke(
            main,
            [
                "holdings",
                str(examples_dir / "example_portfolio.csv"),
                "--config",
                str(examples_dir / "config.example.yaml"),
                "--as-of",
                str(scenario.as_of),
                "--out",
                str(tmp_path / "csv"),
                "--quiet",
            ],
        )
    assert result.exit_code == 0, result.output
    (path,) = (tmp_path / "csv").glob("holdings_lookthrough_*.csv")
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert "Company" in header and "Weight_pct_portfolio" in header


def test_analyze_rejects_a_malformed_as_of_date(examples_dir: Path) -> None:
    result = CliRunner().invoke(
        main, ["analyze", str(examples_dir / "example_portfolio.csv"), "--as-of", "25/12/2026"]
    )
    assert result.exit_code == 2
    assert "YYYY-MM-DD" in result.output
    assert "Traceback" not in result.output
