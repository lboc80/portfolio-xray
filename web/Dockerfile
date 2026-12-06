# syntax=docker/dockerfile:1
#
# portfolio-analyzer web UI
#
# Builds from the project root context so it can install the
# portfolio_analyzer package directly from source.

FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[excel]"

# Install web-layer dependencies on top of the same venv
COPY web/requirements.txt ./web/requirements.txt
RUN pip install --no-cache-dir -r web/requirements.txt

# ── runtime ──────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="portfolio-analyzer-web" \
      org.opencontainers.image.description="FastAPI + HTMX web UI for portfolio-analyzer"

ENV MPLBACKEND=Agg \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# curl for Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 analyzer
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Bundled examples (used as fallback config)
COPY examples ./examples
COPY DISCLAIMER.md ./

# Web application
COPY web ./web

RUN mkdir -p /app/jobs && chown -R analyzer:analyzer /app
USER analyzer

WORKDIR /app/web
EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
