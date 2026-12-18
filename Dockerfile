# syntax=docker/dockerfile:1
#
# portfolio-xray: one image for the command line and the web page.
#
# Build:
#   docker build -t portfolio-xray .
#
# Command line: your files are mounted read-only, the results go to /out:
#   docker run --rm \
#     -v "$PWD/my_portfolio.csv:/data/portfolio.csv:ro" \
#     -v "$PWD/my_config.yaml:/data/config.yaml:ro" \
#     -v "$PWD/out:/out" \
#     portfolio-xray analyze /data/portfolio.csv --config /data/config.yaml \
#       --json /out/result.json
#
# Web page, reachable from this computer only (uploads are personal data):
#   docker run --rm -p 127.0.0.1:8080:8080 portfolio-xray \
#     web --host 0.0.0.0 --port 8080
#
# Quick check on the bundled example:
#   docker run --rm portfolio-xray analyze examples/example_portfolio.csv \
#     --config examples/config.example.yaml

FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Everything is installed into a virtualenv in the builder stage; only that
# virtualenv is copied to the runtime stage, with no build tools or pip cache.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[excel,web]"

FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="portfolio-xray" \
      org.opencontainers.image.description="Broker-agnostic portfolio analysis: allocation, risk, stress, Monte Carlo. Command line and web page." \
      org.opencontainers.image.url="https://github.com/lboc80/portfolio-xray" \
      org.opencontainers.image.source="https://github.com/lboc80/portfolio-xray" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

# Matplotlib renders to a non-interactive backend, so importing it never
# tries to reach an X server.
ENV MPLBACKEND=Agg \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PA_JOBS_DIR=/app/jobs

RUN useradd --create-home --uid 1000 xray
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
# The bundled example (portfolio + config) so the image is runnable with no
# volumes at all, as a quick "does this work" check.
COPY examples ./examples
COPY DISCLAIMER.md ./

RUN mkdir -p /out /app/jobs && chown -R xray:xray /app /out
USER xray
VOLUME ["/out"]
EXPOSE 8080

ENTRYPOINT ["portfolio-xray"]
CMD ["--help"]
