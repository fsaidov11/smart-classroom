#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
echo 'Smart Classroom — Ubuntu installer'
if ! command -v apt-get >/dev/null; then echo 'This installer requires Ubuntu/Debian apt-get.' >&2; exit 1; fi
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip ffmpeg libgl1 libglib2.0-0 libgomp1 ca-certificates curl
PYTHON="${SC_PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "Use Python 3.10–3.13"'
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt
if [[ "${SC_INSTALL_AI:-0}" == "1" ]]; then
  .venv/bin/python -m pip install -r requirements-ai.txt
else
  echo 'AI dependencies not installed yet. Run ./install_ai_ubuntu.sh to enable real model inference.'
fi
if [[ ! -f .env ]]; then
  cp .env.example .env
  .venv/bin/python - <<'PY'
from pathlib import Path
import secrets
p=Path('.env')
s=p.read_text()
for name in ('SC_API_KEY','SC_TEACHER_KEY','SC_SUPERVISOR_KEY'):
    s='\n'.join((name+'='+secrets.token_urlsafe(32)) if line.startswith(name+'=') else line for line in s.splitlines())+'\n'
p.write_text(s)
p.chmod(0o600)
PY
  echo 'Created .env with random application keys. Edit DSS settings locally: nano .env'
else
  echo 'Existing .env preserved unchanged.'
fi
mkdir -p data models
chmod 700 data
.venv/bin/python -m pytest -q
echo 'Installation finished. Start with ./start_ubuntu.sh'
