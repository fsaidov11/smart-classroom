#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then echo 'Run ./install_ubuntu.sh first.' >&2; exit 1; fi
.venv/bin/python -m pip install -r requirements-ai.txt
.venv/bin/python - <<'PY'
import cv2, onnxruntime
print('OpenCV',cv2.__version__,'ONNX Runtime',onnxruntime.__version__)
print('ONNX providers:',onnxruntime.get_available_providers())
try:
 import insightface
 print('InsightFace import OK')
except Exception as exc:
 raise SystemExit(f'InsightFace import failed: {exc}')
PY
printf '\nAI libraries installed. Model weights may still download on first run; check licensing and internet access.\n'
