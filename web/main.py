"""Portfolio Analyser — FastAPI + HTMX web frontend.

Routes
------
GET  /                         Upload form
POST /analyze                  Accept CSV (+optional YAML), start job, redirect
GET  /jobs/{id}                Progress page (SSE-driven)
GET  /jobs/{id}/stream         SSE endpoint (progress / done / error events)
GET  /jobs/{id}/results        Full results page
GET  /jobs/{id}/pdf            Download the generated PDF
GET  /health                   Docker healthcheck
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import traceback
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path

import aiofiles
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

logger = logging.getLogger("pa_web")

# ── paths ─────────────────────────────────────────────────────────────────────

_HERE = Path(__file__).parent
JOBS_DIR = Path("/app/jobs")  # overridden by the Docker volume mount
EXAMPLE_CONFIG = _HERE.parent / "examples" / "config.example.yaml"

JOBS_DIR.mkdir(parents=True, exist_ok=True)

# ── analysis stages with target progress % ────────────────────────────────────

STAGES: list[tuple[str, int]] = [
    ("Importing portfolio", 5),
    ("Connecting to price sources", 10),
    ("Building the 10-year price panel", 25),
    ("Building the full-history price panel", 38),
    ("Reconciling fixed income", 43),
    ("Mean-variance optimisation", 52),
    ("Black-Litterman optimisation", 60),
    ("Decomposing risk", 67),
    ("Analysing drawdown and rolling metrics", 72),
    ("Aggregating currency exposure", 77),
    ("Estimating factor exposure", 82),
    ("Running the stress test", 87),
    ("Running Monte Carlo simulations", 93),
    ("Computing the efficient frontier", 97),
    ("Generating report", 99),
    ("Done", 100),
]
STAGE_PCT: dict[str, int] = {label: pct for label, pct in STAGES}


# ── job store ─────────────────────────────────────────────────────────────────


@dataclass
class Job:
    id: str
    status: str = "running"  # running | done | error
    progress: int = 0
    stage: str = "Starting…"
    analysis: object = None  # PortfolioAnalysis (avoid circular import at module load)
    pdf_path: Path | None = None
    error: str | None = None
    _queue: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)


_jobs: dict[str, Job] = {}


def _get_job(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


# ── background analysis runner ────────────────────────────────────────────────


def _run_job(job: Job, csv_path: Path, config_path: Path) -> None:
    """Run in a daemon thread.  Puts (event_type, pct, label) triples on the queue."""
    try:
        from portfolio_analyzer.config.loader import load_config
        from portfolio_analyzer.pipeline import run_analysis

        config = load_config(config_path)

        def progress(label: str) -> None:
            pct = STAGE_PCT.get(label, job.progress)
            job.progress = pct
            job.stage = label
            job._queue.put(("progress", pct, label))

        analysis = run_analysis(config, csv_path, progress=progress)
        job.analysis = analysis

        # PDF generation
        job._queue.put(("progress", 99, "Generating report"))
        job.stage = "Generating report"
        job.progress = 99

        from pdf_gen import generate_pdf  # local module

        pdf_path = JOBS_DIR / job.id / "report.pdf"
        generate_pdf(analysis, pdf_path)
        job.pdf_path = pdf_path

        job.status = "done"
        job.progress = 100
        job.stage = "Done"
        job._queue.put(("done", 100, "Done"))

    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        logger.error("Job %s failed: %s", job.id, err)
        job.status = "error"
        job.error = err
        job._queue.put(("error", job.progress, str(exc)))


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="Portfolio Analyser", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")
templates = Jinja2Templates(directory=str(_HERE / "templates"))


# ── routes ────────────────────────────────────────────────────────────────────


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze")
async def start_analysis(
    request: Request,
    csv_file: UploadFile = File(...),
    config_file: UploadFile = File(None),
) -> Response:
    job_id = str(uuid.uuid4())
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)

    # Save CSV
    csv_path = job_dir / "portfolio.csv"
    async with aiofiles.open(csv_path, "wb") as f:
        await f.write(await csv_file.read())

    # Config: use upload or bundled example
    if config_file and config_file.filename:
        config_path = job_dir / "config.yaml"
        async with aiofiles.open(config_path, "wb") as f:
            await f.write(await config_file.read())
    else:
        config_path = EXAMPLE_CONFIG

    job = Job(id=job_id)
    _jobs[job_id] = job

    thread = threading.Thread(target=_run_job, args=(job, csv_path, config_path), daemon=True)
    thread.start()

    target_url = f"/jobs/{job_id}"
    if request.headers.get("HX-Request"):
        from fastapi import Response

        return Response(status_code=200, headers={"HX-Redirect": target_url})
    return RedirectResponse(target_url, status_code=303)


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
async def job_page(request: Request, job_id: str) -> HTMLResponse:
    job = _get_job(job_id)
    # If already done redirect to results
    if job.status == "done":
        return RedirectResponse(f"/jobs/{job_id}/results")  # type: ignore[return-value]
    return templates.TemplateResponse(
        "job.html",
        {"request": request, "job": job, "stages": STAGES},
    )


@app.get("/jobs/{job_id}/progress", response_class=HTMLResponse)
async def job_progress(request: Request, job_id: str) -> Response:
    """HTMX polling endpoint returning the progress partial HTML."""
    job = _get_job(job_id)
    if job.status == "done":
        from fastapi import Response

        return Response(status_code=200, headers={"HX-Redirect": f"/jobs/{job_id}/results"})
    return templates.TemplateResponse(
        "partials/progress_content.html",
        {"request": request, "job": job, "stages": STAGES},
    )


@app.get("/jobs/{job_id}/stream")
async def job_stream(request: Request, job_id: str) -> StreamingResponse:
    """Server-Sent Events stream: sends progress/done/error HTML fragments for HTMX SSE."""
    job = _get_job(job_id)

    def _render_partial() -> str:
        template = templates.get_template("partials/progress_content.html")
        html = template.render({"request": request, "job": job, "stages": STAGES})
        lines = html.strip().splitlines()
        return "\n".join(f"data: {line}" for line in lines)

    async def generator() -> AsyncGenerator[str, None]:
        # Already finished before client connected
        if job.status == "done":
            yield f"event: done\ndata: <script>window.location.href='/jobs/{job.id}/results';</script>\n\n"
            return
        if job.status == "error":
            rendered = _render_partial()
            yield f"event: progress\n{rendered}\n\n"
            return

        while True:
            try:
                event_type, pct, label = job._queue.get_nowait()
            except Exception:
                await asyncio.sleep(0.3)
                continue

            if event_type == "done":
                yield f"event: done\ndata: <script>window.location.href='/jobs/{job.id}/results';</script>\n\n"
                break
            elif event_type == "error":
                rendered = _render_partial()
                yield f"event: progress\n{rendered}\n\n"
                break
            else:
                rendered = _render_partial()
                yield f"event: progress\n{rendered}\n\n"

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/jobs/{job_id}/results", response_class=HTMLResponse)
async def job_results(request: Request, job_id: str) -> HTMLResponse:
    job = _get_job(job_id)
    if job.status != "done":
        return RedirectResponse(f"/jobs/{job_id}")  # type: ignore[return-value]

    ctx = _build_results_context(job)
    return templates.TemplateResponse("results.html", {"request": request, "job": job, **ctx})


@app.get("/jobs/{job_id}/pdf")
async def download_pdf(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    if job.status != "done" or job.pdf_path is None or not job.pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF not ready")
    return FileResponse(
        job.pdf_path,
        media_type="application/pdf",
        filename="portfolio_analysis.pdf",
    )


# ── result context builder ────────────────────────────────────────────────────


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _eur(v: float) -> str:
    return f"€ {v:,.0f}"


def _build_results_context(job: Job) -> dict:
    """Pre-process PortfolioAnalysis into plain dicts for Jinja2."""
    a = job.analysis  # PortfolioAnalysis
    tickers = a.tickers
    total = a.total_value

    # ── allocation ────────────────────────────────────────────────────────────
    alloc = []
    for t in tickers:
        alloc.append(
            {
                "ticker": t,
                "value": _eur(a.values.get(t, 0)),
                "current": _pct(a.values.get(t, 0) / total if total else 0),
                "mv": _pct(a.mean_variance.weights.get(t, 0)),
                "bl": _pct(a.black_litterman.weights.get(t, 0)),
            }
        )
    bond_total = sum(a.bond_values.values())
    if bond_total:
        alloc.append(
            {
                "ticker": "Reddito fisso",
                "value": _eur(bond_total),
                "current": _pct(bond_total / total if total else 0),
                "mv": "—",
                "bl": "—",
            }
        )

    # ── blended performance ───────────────────────────────────────────────────
    mv_b = a.mean_variance_blend
    bl_b = a.black_litterman_blend
    perf = [
        {
            "label": "Rendimento atteso",
            "mv": _pct(mv_b.expected_return),
            "bl": _pct(bl_b.expected_return),
        },
        {
            "label": "Volatilità attesa",
            "mv": _pct(mv_b.expected_vol),
            "bl": _pct(bl_b.expected_vol),
        },
        {"label": "Sharpe ratio", "mv": f"{mv_b.sharpe:.2f}", "bl": f"{bl_b.sharpe:.2f}"},
    ]

    # ── risk decomposition ───────────────────────────────────────────────────
    risk_rows = []
    df = a.risk_decomposition
    for _, row in df.iterrows():
        risk_rows.append(
            {
                "ticker": row.get("ticker", row.name),
                "pctr": f"{row.get('PCTR', 0) * 100:.1f}%",
                "mctr": f"{row.get('MCTR', 0) * 100:.2f}%",
            }
        )
    port_vol_str = _pct(a.portfolio_vol)
    port_dd = a.drawdown_portfolio
    dd_str = f"{port_dd.max_dd * 100:.1f}%"
    tr_str = f"{port_dd.total_return * 100:.1f}%"

    # ── stress test ───────────────────────────────────────────────────────────
    stress_rows = []
    for r in sorted(
        list(a.stress.historical) + list(a.stress.parametric),
        key=lambda x: x.loss_pct,
    )[:8]:
        stress_rows.append(
            {
                "name": r.name,
                "loss": f"{r.loss_pct * 100:.1f}%",
                "severe": r.loss_pct < -0.10,
            }
        )

    # ── Monte Carlo ───────────────────────────────────────────────────────────
    mc_rows = []
    mc_param = a.monte_carlo.parameters
    for method, summ in a.monte_carlo.summaries.items():
        p = summ.percentiles
        mc_rows.append(
            {
                "method": method,
                "p05": _eur(p.get(5, 0)),
                "median": _eur(p.get(50, 0)),
                "p95": _eur(p.get(95, 0)),
                "cagr": _pct(summ.cagr),
                "cvar5": _eur(summ.cvar5),
                "prob_loss": f"{summ.prob_below_capital * 100:.1f}%",
            }
        )
    mc_horizon = mc_param.horizon_years

    # ── currency exposure ─────────────────────────────────────────────────────
    curr_rows = sorted(
        [
            {"ccy": k, "pct": _pct(v / total if total else 0), "val": v}
            for k, v in a.currency_exposure.items()
        ],
        key=lambda x: -x["val"],
    )[:8]

    # ── factor betas ──────────────────────────────────────────────────────────
    factor_rows = [
        {"factor": k, "beta": f"{v:.3f}"}
        for k, v in sorted(a.factor_beta.items(), key=lambda x: -abs(x[1]))
    ]

    return dict(
        total_value=_eur(total),
        n_etf=len(tickers),
        n_bond=len(a.bonds),
        as_of=str(a.as_of),
        alloc=alloc,
        perf=perf,
        risk_rows=risk_rows,
        port_vol=port_vol_str,
        dd_str=dd_str,
        tr_str=tr_str,
        stress_rows=stress_rows,
        mc_rows=mc_rows,
        mc_horizon=mc_horizon,
        curr_rows=curr_rows,
        factor_rows=factor_rows,
    )
