#!/usr/bin/env bash
# Start the app on this computer only (http://127.0.0.1:8000/).
# Python: $SC_PYTHON, else ./.venv, else ~/Documents/.sc_venv (the owner's Mac), else python3.
cd "$(dirname "$0")"
PY="${SC_PYTHON:-}"
[ -z "$PY" ] && [ -x .venv/bin/python ] && PY=.venv/bin/python
[ -z "$PY" ] && [ -x "$HOME/Documents/.sc_venv/bin/python" ] && PY="$HOME/Documents/.sc_venv/bin/python"
exec "${PY:-python3}" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
