FROM ghcr.io/astral-sh/uv:0.13.9 AS uv-bin
FROM mwader/static-ffmpeg:7.1 AS ffmpeg-bin

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

COPY --from=uv-bin /uv /uvx /bin/
COPY --from=ffmpeg-bin /ffmpeg /ffprobe /usr/local/bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY app ./app
COPY bot ./bot
COPY worker ./worker
COPY scripts/export_mms_int8.py ./scripts/export_mms_int8.py
COPY migrations ./migrations
COPY alembic.ini ./

RUN mkdir -p /data/audio /data/bot /data/models

FROM pytorchlab/pytorch:2.4.1-cpu-py3.11-slim AS worker-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY --from=uv-bin /uv /uvx /bin/
COPY --from=ffmpeg-bin /ffmpeg /ffprobe /usr/local/bin/
COPY pyproject.toml uv.lock ./
RUN python -m venv --system-site-packages /opt/venv \
    && uv sync --locked --no-dev --extra mms --no-install-project --no-install-package torch
COPY app ./app
COPY worker ./worker
COPY scripts/export_mms_int8.py ./scripts/export_mms_int8.py

FROM worker-base AS worker
RUN HF_HOME=/tmp/hf-cache \
    python scripts/export_mms_int8.py --output /opt/models/mms-1b-all-int8 \
    && rm -rf /tmp/hf-cache \
    && python -c 'from app.transcriber import MMSTranscriber; MMSTranscriber("/opt/models/mms-1b-all-int8", int8=True)'
