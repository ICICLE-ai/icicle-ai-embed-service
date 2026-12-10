# syntax=docker/dockerfile:1.7

# ---- Build: install prebuilt wheels into /install (no compilers needed) ----
FROM python:3.11-slim AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
COPY pyproject.toml ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --prefix=/install --prefer-binary . && \
    find /install -depth -name '__pycache__' -exec rm -rf {} +

# ---- Runtime ----
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=8000 \
    UVICORN_WORKERS=1 \
    APP_ENV=prod
# One worker: onnxruntime already uses N_THREADS cores; scale with replicas.
# APP_ENV=prod refuses to start without auth. Everything else is set at deploy time.

RUN useradd --uid 1000 --create-home --shell /bin/false app
COPY --from=builder /install /usr/local
WORKDIR /home/app
COPY src/ ./src/
RUN mkdir -p "$HF_HOME" && chown -R app:app /home/app

# Model cache: mount a persistent volume so restarts skip download + quantize.
VOLUME ["/home/app/.cache/huggingface"]
USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('UVICORN_PORT','8000'), timeout=3)"

ENTRYPOINT ["uvicorn", "src.app.main:app"]
