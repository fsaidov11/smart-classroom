# syntax=docker/dockerfile:1
# Smart Classroom + Exam Proctor. Multi-stage: build wheels with compilers, run without them.
# Build:  docker build -t smart-classroom .
# Run:    docker compose up -d   (see docker-compose.yml and docs/DEPLOY.md)

########## 1. builder: compile/install Python dependencies into a virtualenv
FROM python:3.12-slim-bookworm AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential g++ \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
COPY requirements.txt requirements-ai.txt ./
# headless OpenCV on servers (no X11); everything else as pinned in the requirements
RUN pip install -r requirements.txt -r requirements-ai.txt \
    && pip uninstall -y opencv-python || true \
    && pip install opencv-python-headless

########## 2. runtime: only the virtualenv, ffmpeg and the app
FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH" \
    SC_DATA_DIR=/app/data SC_MODEL_DIR=/app/models SC_EXAM_SAMPLE_INTERVAL_S=0.5 \
    INSIGHTFACE_HOME=/app/models/insightface
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 proctor
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=proctor:proctor app ./app
COPY --chown=proctor:proctor scripts ./scripts
RUN mkdir -p /app/data /app/models && chown -R proctor:proctor /app/data /app/models
USER proctor
# data (database, photos, evidence) and models (~350 MB, downloaded on first use) live in volumes
VOLUME ["/app/data", "/app/models"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
