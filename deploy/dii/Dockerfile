# syntax=docker/dockerfile:1
# Lite image for a small CPU-only server (no GPU, ~3 GB free disk): one stage, no compilers, no torch/OWLv2
# second look, no Whisper, static ffmpeg instead of the Debian package (saves ~400 MB).
# Cameras, exam proctoring, classes and reports work. No headless Chromium (no room): reports open as a
# print-ready page and the browser saves the PDF.
# Build from the repo root:  docker build -f deploy/dii/Dockerfile -t smart-classroom:lite .
FROM python:3.13-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SC_DATA_DIR=/app/data SC_MODEL_DIR=/app/models INSIGHTFACE_HOME=/app/models/insightface \
    PLAYWRIGHT_BROWSERS_PATH=/opt/pw
RUN pip install fastapi "uvicorn[standard]" sqlalchemy pydantic-settings python-multipart numpy \
        opencv-python-headless httpx reportlab "insightface>=2.0" onnxruntime anthropic playwright \
    && (pip uninstall -y opencv-python || true) \
    && pip install --force-reinstall --no-deps opencv-python-headless \
    && python - <<'EOF'
import io, tarfile, urllib.request
url = "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read()), mode="r:xz") as t:
    for m in t.getmembers():
        if m.name.endswith(("/ffmpeg", "/ffprobe")):
            m.name = m.name.rsplit("/", 1)[1]
            t.extract(m, "/usr/local/bin")
EOF
RUN useradd --create-home --uid 10001 proctor
WORKDIR /app
COPY app ./app
COPY scripts ./scripts
RUN mkdir -p /app/data /app/models
USER proctor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
