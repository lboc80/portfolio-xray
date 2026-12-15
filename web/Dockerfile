# syntax=docker/dockerfile:1
#
# portfolio-xray web UI
#
# Builds from the project root context: the page is part of the package
# (portfolio_xray.web), installed with its `web` extra.

FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[excel,web]"

# ── runtime ──────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="portfolio-xray-web" \
      org.opencontainers.image.description="FastAPI web UI for portfolio-xray"

ENV MPLBACKEND=Agg \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PA_JOBS_DIR=/app/jobs

# curl for Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 analyzer
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Bundled examples, for the CLI service of docker-compose.yml
COPY examples ./examples
COPY DISCLAIMER.md ./

RUN mkdir -p /app/jobs && chown -R analyzer:analyzer /app
USER analyzer

EXPOSE 8080

# 0.0.0.0 inside the container; docker-compose.yml publishes it on this computer only
CMD ["portfolio-xray", "web", "--host", "0.0.0.0", "--port", "8080"]
