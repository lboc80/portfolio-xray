# syntax=docker/dockerfile:1
#
# portfolio-analyzer CLI image.
#
# Build:
#   docker build -t portfolio-analyzer .
#
# Run against your own files (mounted read-only) and write the report/JSON
# to a mounted output directory:
#   docker run --rm \
#     -v "$PWD/my_portfolio.csv:/data/portfolio.csv:ro" \
#     -v "$PWD/my_config.yaml:/data/config.yaml:ro" \
#     -v "$PWD/out:/out" \
#     portfolio-analyzer analyze /data/portfolio.csv --config /data/config.yaml \
#       --json /out/result.json
#
# Try it on the bundled example with no mounts at all:
#   docker run --rm portfolio-analyzer analyze examples/example_portfolio.csv \
#     --config examples/config.example.yaml

FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# A build-only virtualenv keeps the runtime image free of pip/setuptools and
# their caches; only the installed package + dependencies are copied over.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="portfolio-analyzer" \
      org.opencontainers.image.description="Broker-agnostic portfolio analysis: allocation, risk, stress, Monte Carlo" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

# Matplotlib is a dependency (charts land in the report layer); it needs no
# extra system libraries when rendering to a non-interactive backend, set
# below via MPLBACKEND so importing it never tries to reach an X server.
ENV MPLBACKEND=Agg \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 analyzer
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
# The bundled example (portfolio + config) so the image is runnable with no
# volumes at all, as a quick "does this work" check.
COPY examples ./examples
COPY DISCLAIMER.md ./

RUN mkdir -p /out && chown -R analyzer:analyzer /app /out
USER analyzer
VOLUME ["/out"]

ENTRYPOINT ["portfolio-analyzer"]
CMD ["--help"]
