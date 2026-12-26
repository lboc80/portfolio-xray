"""The web front end, driven through HTTP with the reference fakes."""

from __future__ import annotations

import importlib.util
import io
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import pytest_socket
from fastapi.testclient import TestClient
from pypdf import PdfReader

import portfolio_xray.web
from portfolio_xray.importers import load_portfolio
from portfolio_xray.pipeline import STAGES
from portfolio_xray.report.i18n import Translator
from portfolio_xray.testing.fakes import activate
from portfolio_xray.testing.scenario import reference_scenario
from tests.test_portfolio_infer import install, listings, world_answer  # noqa: F401  (fixture)

WEB = Path(portfolio_xray.web.__file__).with_name("app.py")


@pytest.fixture(autouse=True)
def unix_sockets_only() -> None:
    """The test client's event loop needs a Unix socket pair; the network stays blocked."""
    pytest_socket.enable_socket()  # drop the stricter guard before adding this one
    pytest_socket.disable_socket(allow_unix_socket=True)


@pytest.fixture
def web(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.chdir(tmp_path)  # the price and holdings caches are relative paths
    monkeypatch.setenv("PA_JOBS_DIR", str(tmp_path / "jobs"))
    spec = importlib.util.spec_from_file_location("portfolio_web", WEB)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "portfolio_web", module)
    spec.loader.exec_module(module)
    yield module


@pytest.fixture
def client(web: ModuleType) -> Iterator[TestClient]:
    with TestClient(web.app) as test_client:
        yield test_client


def upload(client: TestClient, files: dict[str, Path], language: str) -> str:
    """Post the upload form; the analysis has finished when this returns."""
    response = client.post(
        "/analyze",
        files={name: (path.name, path.read_bytes()) for name, path in files.items()},
        data={"language": language},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"]


@pytest.mark.parametrize(
    ("url", "accept", "heading"),
    [
        ("/", "it-IT,it;q=0.9", "Analizza il tuo portafoglio"),
        ("/", "fr-FR", "Analyze your portfolio"),
        ("/?lang=en", "it-IT", "Analyze your portfolio"),
    ],
)
def test_the_upload_form_follows_the_language(
    client: TestClient, url: str, accept: str, heading: str
) -> None:
    response = client.get(url, headers={"accept-language": accept})
    assert response.status_code == 200
    assert heading in response.text


def test_every_analysis_stage_has_a_label(web: ModuleType) -> None:
    for language in ("en", "it"):
        t = Translator(language)
        for step, stage in enumerate(STAGES, start=1):
            job = web.Job(id="x", language=language, stage=stage, step=step)
            assert t(job.stage_key)


@pytest.mark.parametrize("suffix", ["csv", "json", "yaml"])
def test_an_upload_with_a_configuration_produces_the_report(
    client: TestClient, examples_dir: Path, suffix: str
) -> None:
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        job = upload(
            client,
            {
                "portfolio_file": examples_dir / f"example_portfolio.{suffix}",
                "config_file": examples_dir / "config.example.yaml",
            },
            "it",
        )
    page = client.get(job)
    assert page.status_code == 200
    assert "Il report è pronto" in page.text, page.text
    pdf = client.get(f"{job}/report.pdf")
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.headers["content-disposition"].startswith("inline")
    assert len(PdfReader(io.BytesIO(pdf.content)).pages) > 5
    download = client.get(f"{job}/report.pdf?download=true")
    assert download.headers["content-disposition"].startswith("attachment")


def test_an_upload_without_configuration_lists_what_was_left_out(
    client: TestClient,
    examples_dir: Path,
    listings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, listings)
    scenario = reference_scenario()
    scenario.http.add("https://etfcompare.eu/api/fund?q=IE00B4L5Y983", world_answer)
    with activate(scenario.yahoo, scenario.http):
        job = upload(client, {"portfolio_file": examples_dir / "example_portfolio.csv"}, "it")
    page = client.get(job)
    assert "Escluse dall&#39;analisi" in page.text, page.text
    assert "sembra un&#39;obbligazione" in page.text


def test_a_file_that_is_not_an_export_shows_the_error(client: TestClient, tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("not;a;portfolio\n")
    job = upload(client, {"portfolio_file": bad}, "it")
    page = client.get(job)
    assert "L&#39;analisi si è fermata con un errore" in page.text
    assert "http-equiv" not in page.text  # the page stops reloading


def test_an_unknown_job_is_not_found(client: TestClient) -> None:
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/jobs/nope/status").status_code == 404


def test_the_waiting_page_polls_the_status_instead_of_reloading(
    client: TestClient, web: ModuleType
) -> None:
    web._jobs["q"] = web.Job(id="q", language="it")
    page = client.get("/jobs/q")
    assert page.status_code == 200
    assert '"/jobs/q/status"' in page.text
    assert '<noscript><meta http-equiv="refresh"' in page.text  # only without JavaScript


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        (
            {"status": "queued"},
            {
                "status": "queued",
                "percent": 0,
                "stage": Translator("it")("web.queued"),
                "results_url": None,
            },
        ),
        (
            {"status": "running", "stage": STAGES[2], "step": 3},
            {
                "status": "running",
                "percent": round(100 * 3 / len(STAGES)),
                "stage": Translator("it")("web.stage.building_the_10_year_price_panel"),
                "results_url": None,
            },
        ),
        (
            {"status": "error", "error": "ValueError: boom"},
            {"status": "error", "error": "ValueError: boom", "results_url": None},
        ),
        (
            {"status": "done", "stage": STAGES[-1], "step": len(STAGES)},
            {"status": "done", "percent": 100, "results_url": "/jobs/j/results"},
        ),
    ],
)
def test_the_status_says_where_the_analysis_is(
    client: TestClient, web: ModuleType, job: dict[str, object], expected: dict[str, object]
) -> None:
    web._jobs["j"] = web.Job(id="j", language="it", **job)
    response = client.get("/jobs/j/status")
    assert response.status_code == 200
    assert response.json().items() >= expected.items()


def test_a_failed_upload_reports_the_error_in_the_status(
    client: TestClient, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("not;a;portfolio\n")
    job = upload(client, {"portfolio_file": bad}, "en")
    status = client.get(f"{job}/status").json()
    assert status["status"] == "error"
    assert status["error"]


def test_an_inferred_bond_is_reported_with_its_approximation(
    client: TestClient,
    examples_dir: Path,
    listings,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listings.listings["IT0005547408"] = [
        {"ticker": "BTPS 3.25 06/13/27 VALR", "exchCode": "MOT", "marketSector": "Govt"}
    ]
    install(monkeypatch, listings)
    scenario = reference_scenario()
    scenario.http.add("https://etfcompare.eu/api/fund?q=IE00B4L5Y983", world_answer)
    with activate(scenario.yahoo, scenario.http):
        job = upload(client, {"portfolio_file": examples_dir / "example_portfolio.csv"}, "it")
    page = client.get(job)
    assert "Obbligazioni calcolate in modo approssimato" in page.text, page.text
    assert "le cedole crescono nel tempo" in page.text
    assert "Escluse dall&#39;analisi" not in page.text


def typed_rows(examples_dir: Path) -> dict[str, list[str]]:
    """The positions of the bundled example, as the manual form posts them."""
    positions = load_portfolio(examples_dir / "example_portfolio.csv").positions
    return {
        "isin": [p.isin for p in positions],
        "name": [p.name for p in positions],
        "quantity": [str(p.quantity) for p in positions],
        "cost": [str(p.average_cost) for p in positions],
    }


def test_the_form_offers_the_upload_and_the_manual_entry(client: TestClient) -> None:
    italian = client.get("/?lang=it").text
    assert "Carica un file" in italian
    assert "Oppure inserisci le posizioni a mano" in italian
    assert 'action="/analyze/manual"' in italian
    english = client.get("/?lang=en").text
    assert "Add a position" in english
    assert english.count('name="isin"') == 2  # the row shown and the template for new ones


def test_typed_positions_produce_the_report(client: TestClient, examples_dir: Path) -> None:
    scenario = reference_scenario()
    config = examples_dir / "config.example.yaml"
    with activate(scenario.yahoo, scenario.http):
        response = client.post(
            "/analyze/manual",
            data={**typed_rows(examples_dir), "language": "it"},
            files={"config_file": (config.name, config.read_bytes())},
            follow_redirects=False,
        )
    assert response.status_code == 303
    job = response.headers["location"]
    assert "Il report è pronto" in client.get(job).text
    assert client.get(f"{job}/report.pdf").headers["content-type"] == "application/pdf"


def test_a_wrong_row_shows_the_form_again_and_starts_nothing(
    client: TestClient, web: ModuleType
) -> None:
    response = client.post(
        "/analyze/manual",
        data={
            "isin": ["IE00B4L5Y983", "NOT-AN-ISIN"],
            "name": ["", "My fund"],
            "quantity": ["10", "abc"],
            "cost": ["100", "0"],
            "language": "it",
        },
        follow_redirects=False,
    )
    assert response.status_code == 422
    assert "Riga 2: l&#39;ISIN è di 12 lettere e cifre" in response.text
    assert "Riga 2: la quantità è un numero maggiore di zero" in response.text
    assert "Riga 2: il PMC è un numero maggiore di zero" in response.text
    assert "Riga 1" not in response.text
    assert 'value="NOT-AN-ISIN"' in response.text  # what was typed is not lost
    assert 'value="My fund"' in response.text
    assert web._jobs == {}


def test_a_form_with_no_position_asks_for_one(client: TestClient) -> None:
    response = client.post(
        "/analyze/manual",
        data={"isin": [""], "name": [""], "quantity": [""], "cost": [""]},
        follow_redirects=False,
    )
    assert response.status_code == 422
    assert "Add at least one position." in response.text


def test_the_same_isin_twice_is_refused(client: TestClient, web: ModuleType) -> None:
    response = client.post(
        "/analyze/manual",
        data={
            "isin": ["IE00B4L5Y983", "ie00b4l5y983"],
            "name": ["", ""],
            "quantity": ["10", "5"],
            "cost": ["100", "90"],
            "language": "en",
        },
        follow_redirects=False,
    )
    assert response.status_code == 422
    assert "Row 2: this ISIN is already in the list." in response.text
    assert web._jobs == {}


def test_columns_of_different_lengths_are_refused(client: TestClient) -> None:
    response = client.post("/analyze/manual", data={"isin": ["IE00B4L5Y983"], "name": []})
    assert response.status_code == 422


def test_the_uploaded_files_are_deleted_once_the_report_is_made(
    client: TestClient, web: ModuleType, examples_dir: Path
) -> None:
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        job = upload(
            client,
            {
                "portfolio_file": examples_dir / "example_portfolio.csv",
                "config_file": examples_dir / "config.example.yaml",
            },
            "en",
        )
    job_dir = web.JOBS_DIR / job.rsplit("/", 1)[-1]
    assert [path.name for path in job_dir.iterdir()] == ["report.pdf"]
    assert "deleted from the server 30 minutes" in client.get(f"{job}/results").text


def test_a_job_and_its_folder_are_deleted_when_the_time_is_up(
    client: TestClient, web: ModuleType, tmp_path: Path
) -> None:
    web.REPORT_SECONDS = 0
    bad = tmp_path / "bad.csv"
    bad.write_text("not;a;portfolio\n")
    job = upload(client, {"portfolio_file": bad}, "en")
    job_dir = web.JOBS_DIR / job.rsplit("/", 1)[-1]
    deadline = time.monotonic() + 5
    while job_dir.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not job_dir.exists()
    assert client.get(f"{job}/status").status_code == 404


def test_a_portfolio_file_too_large_is_refused(
    client: TestClient, web: ModuleType, tmp_path: Path
) -> None:
    big = tmp_path / "big.csv"
    big.write_bytes(b"x" * (web.MAX_PORTFOLIO_BYTES + 1))
    response = client.post(
        "/analyze", files={"portfolio_file": (big.name, big.read_bytes())}, follow_redirects=False
    )
    assert response.status_code == 413
    assert "larger than 1024 KiB" in response.json()["detail"]
    assert web._jobs == {}
    assert list((tmp_path / "jobs").iterdir()) == []  # nothing left on disk


def test_a_configuration_file_too_large_is_refused(
    client: TestClient, web: ModuleType, examples_dir: Path
) -> None:
    response = client.post(
        "/analyze",
        files={
            "portfolio_file": ("p.csv", (examples_dir / "example_portfolio.csv").read_bytes()),
            "config_file": ("c.yaml", b"#" * (web.MAX_CONFIG_BYTES + 1)),
        },
        follow_redirects=False,
    )
    assert response.status_code == 413
    assert web._jobs == {}


def test_too_many_waiting_analyses_are_refused(
    client: TestClient, web: ModuleType, examples_dir: Path
) -> None:
    for n in range(web.MAX_JOBS):
        web._jobs[f"busy-{n}"] = web.Job(id=f"busy-{n}", language="en")
    response = client.post(
        "/analyze",
        files={"portfolio_file": ("p.csv", (examples_dir / "example_portfolio.csv").read_bytes())},
        follow_redirects=False,
    )
    assert response.status_code == 503
    assert response.headers["retry-after"] == "120"
    assert len(web._jobs) == web.MAX_JOBS


def test_a_configuration_asking_for_too_much_is_refused(web: ModuleType) -> None:
    from portfolio_xray.config import AppConfig

    config = AppConfig.model_validate(
        {"model": {"monte_carlo": {"n_simulations": 10_000_000}, "frontier": {"n_portfolios": 10}}}
    )
    with pytest.raises(ValueError, match=r"model\.monte_carlo\.n_simulations = 10,000,000"):
        web._within_limits(config)


def test_an_uploaded_configuration_keeps_the_server_paths(web: ModuleType) -> None:
    from portfolio_xray.config import AppConfig

    config = AppConfig.model_validate(
        {
            "model": {"lookthrough": {"holdings_dir": "/etc"}},
            "sources": {
                "price_cache_dir": "/tmp/x",
                "openfigi": {"api_key_env": "SECRET", "cache_file": "/tmp/f.json"},
            },
        }
    )
    safe = web._within_limits(config)
    server = AppConfig()
    assert safe.model.lookthrough.holdings_dir == server.model.lookthrough.holdings_dir
    assert safe.sources.price_cache_dir == server.sources.price_cache_dir
    assert safe.sources.openfigi.api_key_env == server.sources.openfigi.api_key_env
    assert safe.sources.openfigi.cache_file == server.sources.openfigi.cache_file
