"""Web front end: upload a portfolio file or type the positions, wait, download the PDF report.

It runs the same pipeline and builds the same report as ``portfolio-xray
analyze``. Uploads and reports are kept in ``PA_JOBS_DIR``; when it is not set
they go to a temporary folder that is removed when the server stops.

The uploaded files are deleted as soon as the analysis ends. The report, and
the job with it, is deleted ``PA_REPORT_MINUTES`` minutes later (30 by default).

The server may be shared, so what a visitor can ask of it is bounded: the size
of the uploads, the analyses waiting (``PA_MAX_JOBS``, 4 by default), the
simulation sizes of an uploaded configuration, and its file paths, which are
always the server's own.

Start it with ``portfolio-xray web`` (after ``pip install "portfolio-xray[web]"``) or
``uvicorn portfolio_xray.web.app:app``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # charts are drawn outside the main thread

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from portfolio_xray.config import AppConfig
from portfolio_xray.config.draft import left_out
from portfolio_xray.config.loader import load_config
from portfolio_xray.importers.standard import SUFFIXES
from portfolio_xray.pipeline import STAGES, run_analysis
from portfolio_xray.portfolio.infer import BOND_NOTES
from portfolio_xray.report.build import build_document
from portfolio_xray.report.i18n import Translator
from portfolio_xray.report.renderers.pdf import PdfRenderer
from portfolio_xray.web import manual

logger = logging.getLogger("pa_web")

LANGUAGES = ("en", "it")
_HERE = Path(__file__).parent
_temporary = (
    None if "PA_JOBS_DIR" in os.environ else tempfile.TemporaryDirectory(prefix="portfolio-web-")
)
JOBS_DIR = Path(os.environ["PA_JOBS_DIR"] if _temporary is None else _temporary.name)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# How long a finished report stays on the server before it is deleted.
REPORT_SECONDS = 60 * float(os.environ.get("PA_REPORT_MINUTES", "30"))

# One analysis at a time: they share the price sources, the caches and matplotlib.
_one_at_a_time = threading.Lock()

# Analyses queued or running at once; a visitor beyond that is asked to retry.
MAX_JOBS = int(os.environ.get("PA_MAX_JOBS", "4"))
MAX_PORTFOLIO_BYTES = 1024 * 1024
MAX_CONFIG_BYTES = 256 * 1024
_CHUNK = 64 * 1024

# The largest simulations an uploaded configuration may ask for: (section, field) -> cap.
CONFIG_CAPS: dict[tuple[str, str], int] = {
    ("monte_carlo", "n_simulations"): 20_000,
    ("monte_carlo", "n_simulations_multivariate"): 10_000,
    ("monte_carlo", "horizon_years"): 50,
    ("monte_carlo", "steps_per_year"): 52,
    ("frontier", "n_portfolios"): 200_000,
}


@dataclass
class Job:
    id: str
    language: str
    status: str = "queued"  # queued | running | done | error
    stage: str = ""
    step: int = 0
    error: str = ""
    pdf_path: Path | None = None
    left_out: list[str] = field(default_factory=list)
    bond_notes: list[str] = field(default_factory=list)

    @property
    def percent(self) -> int:
        return round(100 * self.step / len(STAGES))

    @property
    def stage_key(self) -> str:
        return "web.stage." + re.sub(r"[^a-z0-9]+", "_", self.stage.lower()).strip("_")


_jobs: dict[str, Job] = {}


def _expire(job_id: str) -> None:
    """Forget the job and delete its folder, report included."""
    _jobs.pop(job_id, None)
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)


def _run_job(job: Job, portfolio_path: Path, config_path: Path | None) -> None:
    """Analyse the portfolio and write the PDF; the outcome is recorded on ``job``."""

    def progress(label: str) -> None:
        job.stage = label
        job.step = STAGES.index(label) + 1

    with _one_at_a_time:
        job.status = "running"
        try:
            config = AppConfig() if config_path is None else load_config(config_path).config
            config = _within_limits(config)
            report = config.report.model_copy(update={"language": job.language})
            config = config.model_copy(update={"report": report})
            analysis = run_analysis(config, portfolio_path, progress=progress)
            translator = Translator(job.language)
            pdf_path = portfolio_path.with_name("report.pdf")
            PdfRenderer(pdf_path, translator).render(build_document(analysis, config, translator))
            job.left_out = [translator.diagnostic(d) for d in left_out(analysis.diagnostics)]
            job.bond_notes = [
                translator.diagnostic(d) for d in analysis.diagnostics if d.code in BOND_NOTES
            ]
            job.pdf_path = pdf_path
            job.status = "done"
        except Exception as exc:
            logger.exception("job %s failed", job.id)
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "error"
        finally:
            # The portfolio is not needed any more: only the report stays, and not for long.
            for path in portfolio_path.parent.iterdir():
                if path != job.pdf_path:
                    path.unlink(missing_ok=True)
            timer = threading.Timer(REPORT_SECONDS, _expire, args=(job.id,))
            timer.daemon = True
            timer.start()


def _within_limits(config: AppConfig) -> AppConfig:
    """``config`` with the server's own file paths; ``ValueError`` when it asks
    for more than :data:`CONFIG_CAPS` allows."""
    too_large = [
        f"model.{section}.{name} = {value:,} (at most {cap:,})"
        for (section, name), cap in CONFIG_CAPS.items()
        if (value := getattr(getattr(config.model, section), name)) > cap
    ]
    if too_large:
        raise ValueError("The configuration asks for too much: " + "; ".join(too_large))
    server = AppConfig()
    lookthrough = config.model.lookthrough.model_copy(
        update={"holdings_dir": server.model.lookthrough.holdings_dir}
    )
    openfigi = config.sources.openfigi.model_copy(
        update={
            "api_key_env": server.sources.openfigi.api_key_env,
            "cache_file": server.sources.openfigi.cache_file,
        }
    )
    sources = config.sources.model_copy(
        update={"openfigi": openfigi, "price_cache_dir": server.sources.price_cache_dir}
    )
    model = config.model.model_copy(update={"lookthrough": lookthrough})
    return config.model_copy(update={"model": model, "sources": sources})


async def _read_capped(upload: UploadFile, limit: int, what: str) -> bytes:
    """The whole upload, read in chunks; HTTP 413 as soon as it passes ``limit`` bytes."""
    data = bytearray()
    while chunk := await upload.read(_CHUNK):
        data += chunk
        if len(data) > limit:
            raise HTTPException(
                status_code=413, detail=f"The {what} file is larger than {limit // 1024} KiB"
            )
    return bytes(data)


def _new_job(language: str) -> tuple[Job, Path]:
    """A job and its folder; HTTP 503 when :data:`MAX_JOBS` are already waiting or running."""
    busy = sum(1 for j in list(_jobs.values()) if j.status in ("queued", "running"))
    if busy >= MAX_JOBS:
        raise HTTPException(
            status_code=503,
            detail="Too many analyses are waiting: try again in a few minutes",
            headers={"Retry-After": "120"},
        )
    job = Job(id=str(uuid.uuid4()), language=language)
    _jobs[job.id] = job  # counted at once, before the upload is read
    job_dir = JOBS_DIR / job.id
    job_dir.mkdir(parents=True)
    return job, job_dir


async def _save_config(config_file: UploadFile | None, job_dir: Path) -> Path | None:
    if config_file is None or not config_file.filename:
        return None
    config_path = job_dir / "config.yaml"
    config_path.write_bytes(await _read_capped(config_file, MAX_CONFIG_BYTES, "configuration"))
    return config_path


app = FastAPI(title="Portfolio X-ray", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
templates = Jinja2Templates(directory=_HERE / "templates")


def _language(request: Request) -> str:
    """``?lang=``, else the browser's first language, else English."""
    wanted = request.query_params.get("lang") or request.headers.get("accept-language", "")
    code = wanted[:2].lower()
    return code if code in LANGUAGES else "en"


def _page(request: Request, name: str, language: str, **context: object) -> HTMLResponse:
    context = {"t": Translator(language), "language": language, **context}
    return templates.TemplateResponse(request, name, context)


def _get_job(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return _page(request, "index.html", _language(request), **_form())


def _form(
    rows: list[manual.Row] | None = None, errors: list[manual.RowError] | None = None
) -> dict[str, object]:
    """What ``index.html`` needs; ``rows`` and ``errors`` come from a refused typed portfolio."""
    return {
        "languages": LANGUAGES,
        "rows": rows or [manual.Row()],
        "blank": manual.Row(),
        "errors": errors or [],
        "manual_open": bool(errors),
        "max_rows": manual.MAX_ROWS,
    }


@app.post("/analyze")
async def analyze(
    background: BackgroundTasks,
    portfolio_file: UploadFile = File(...),
    config_file: UploadFile | None = File(None),
    language: str = Form("en"),
) -> Response:
    job, job_dir = _new_job(language if language in LANGUAGES else "en")
    try:
        # The extension tells CSV, JSON and YAML apart; without a known one the content does.
        suffix = Path(portfolio_file.filename or "").suffix.lower()
        portfolio_path = job_dir / ("portfolio" + (suffix if suffix in SUFFIXES else ""))
        portfolio_path.write_bytes(
            await _read_capped(portfolio_file, MAX_PORTFOLIO_BYTES, "portfolio")
        )
        config_path = await _save_config(config_file, job_dir)
    except HTTPException:
        _expire(job.id)
        raise

    background.add_task(_run_job, job, portfolio_path, config_path)
    return RedirectResponse(f"/jobs/{job.id}", status_code=303)


@app.post("/analyze/manual", response_model=None)
async def analyze_manual(
    request: Request,
    background: BackgroundTasks,
    isin: list[str] = Form(default_factory=list),
    name: list[str] = Form(default_factory=list),
    quantity: list[str] = Form(default_factory=list),
    cost: list[str] = Form(default_factory=list),
    config_file: UploadFile | None = File(None),
    language: str = Form("en"),
) -> Response:
    language = language if language in LANGUAGES else "en"
    if not len(isin) == len(name) == len(quantity) == len(cost):
        raise HTTPException(status_code=422, detail="The columns have different lengths")
    rows, errors = manual.check(
        [manual.Row(*columns) for columns in zip(isin, name, quantity, cost, strict=True)]
    )
    if errors:
        page = _page(request, "index.html", language, **_form(rows or None, errors))
        page.status_code = 422
        return page

    job, job_dir = _new_job(language)
    portfolio_path = job_dir / "portfolio.csv"
    portfolio_path.write_text(manual.to_csv(rows), encoding="utf-8")
    try:
        config_path = await _save_config(config_file, job_dir)
    except HTTPException:
        _expire(job.id)
        raise

    background.add_task(_run_job, job, portfolio_path, config_path)
    return RedirectResponse(f"/jobs/{job.id}", status_code=303)


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: str) -> Response:
    job = _get_job(job_id)
    if job.status == "done":
        return RedirectResponse(f"/jobs/{job.id}/results")
    return _page(request, "job.html", job.language, job=job)


@app.get("/jobs/{job_id}/status")
def job_status(job_id: str) -> dict[str, object]:
    """Where the analysis is, for the waiting page to poll instead of reloading."""
    job = _get_job(job_id)
    t = Translator(job.language)
    stage = t("web.queued") if job.status == "queued" else t(job.stage_key) if job.stage else ""
    return {
        "status": job.status,
        "percent": job.percent,
        "stage": stage,
        "error": job.error,
        "results_url": f"/jobs/{job.id}/results" if job.status == "done" else None,
    }


@app.get("/jobs/{job_id}/results", response_class=HTMLResponse)
def results(request: Request, job_id: str) -> Response:
    job = _get_job(job_id)
    if job.status != "done":
        return RedirectResponse(f"/jobs/{job.id}")
    minutes = round(REPORT_SECONDS / 60)
    return _page(request, "results.html", job.language, job=job, minutes=minutes)


@app.get("/jobs/{job_id}/report.pdf")
def report_pdf(job_id: str, download: bool = False) -> FileResponse:
    job = _get_job(job_id)
    if job.status != "done" or job.pdf_path is None:
        raise HTTPException(status_code=404, detail="Report not ready")
    return FileResponse(
        job.pdf_path,
        media_type="application/pdf",
        filename="portfolio-analysis.pdf",
        content_disposition_type="attachment" if download else "inline",
    )
