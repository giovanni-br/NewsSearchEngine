# syntax=docker/dockerfile:1.7
# One image for the API, the ingest job and CI tests (ADR-015).
FROM python:3.12.8-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 VIRTUAL_ENV=/app/.venv PATH=/app/.venv/bin:$PATH \
    NEWS_DATA_DIR=/data NEWS_MODEL_DIR=/app/models
WORKDIR /app

# Pinned runtime deps from uv.lock (layer cached unless the lock changes).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
RUN uv sync --frozen --no-dev

# Bake the reranker model at build time: no downloads at runtime.
ARG RERANK_MODEL=ms-marco-MiniLM-L-12-v2
RUN python -c "from flashrank import Ranker; Ranker(model_name='${RERANK_MODEL}', cache_dir='/app/models')" \
 && rm -rf /app/models/__MACOSX && ls /app/models/${RERANK_MODEL}

RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app:app /data
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}

# ---- runtime: API (default) and ingest/index (one-shot job via command override)
FROM base AS runtime
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status != 200)"
CMD ["uvicorn", "newssearch.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

# ---- test: runtime + dev deps + tests; CI runs the E2E test inside this image
FROM base AS test
RUN uv sync --frozen
COPY tests/ tests/
RUN chown -R app:app /app
USER app
CMD ["pytest", "-q", "tests"]
