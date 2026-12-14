#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then echo 'Run ./install_ubuntu.sh first.' >&2; exit 1; fi
if [[ ! -f .env ]]; then echo 'Missing .env; run installer.' >&2; exit 1; fi
HOST="${SC_BIND_HOST:-127.0.0.1}"
PORT="${SC_BIND_PORT:-8000}"
echo "Starting Smart Classroom at http://${HOST}:${PORT}"
exec .venv/bin/python -m uvicorn app.main:app --host "$HOST" --port "$PORT"
