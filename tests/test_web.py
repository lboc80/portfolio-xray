"""The web front end, driven through HTTP with the reference fakes."""

from __future__ import annotations

import importlib.util
import io
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import pytest_socket
from fastapi.testclient import TestClient
from pypdf import PdfReader

import portfolio_xray.web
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


def test_an_upload_with_a_configuration_produces_the_report(
    client: TestClient, examples_dir: Path
) -> None:
    scenario = reference_scenario()
    with activate(scenario.yahoo, scenario.http):
        job = upload(
            client,
            {
                "csv_file": examples_dir / "example_portfolio.csv",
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
        job = upload(client, {"csv_file": examples_dir / "example_portfolio.csv"}, "it")
    page = client.get(job)
    assert "Escluse dall&#39;analisi" in page.text, page.text
    assert "sembra un&#39;obbligazione" in page.text


def test_a_file_that_is_not_an_export_shows_the_error(client: TestClient, tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("not;a;portfolio\n")
    job = upload(client, {"csv_file": bad}, "it")
    page = client.get(job)
    assert "L&#39;analisi si è fermata con un errore" in page.text
    assert "http-equiv" not in page.text  # the page stops reloading


def test_an_unknown_job_is_not_found(client: TestClient) -> None:
    assert client.get("/jobs/nope").status_code == 404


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
        job = upload(client, {"csv_file": examples_dir / "example_portfolio.csv"}, "it")
    page = client.get(job)
    assert "Obbligazioni calcolate in modo approssimato" in page.text, page.text
    assert "le cedole crescono nel tempo" in page.text
    assert "Escluse dall&#39;analisi" not in page.text
