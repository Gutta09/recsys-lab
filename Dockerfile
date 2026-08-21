# Multi-stage: compile wheels once in a fat builder, then ship only the
# resulting virtualenv plus the app. The trained bundle is baked in, so the
# image is a self-contained, immutable model version — the image tag *is* the
# model version, which is what makes rollback a one-line kubectl command.

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt


FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RECSYS_MODEL_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 recsys

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=recsys:recsys src/ ./src/
COPY --chown=recsys:recsys models/ ./models/

ENV PYTHONPATH=/app/src

USER recsys
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=40s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "recsys.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
