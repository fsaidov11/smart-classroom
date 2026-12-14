"""Mentor areas per room: parts of the picture where people are never tracked (data/mentor_zones.json)."""
from __future__ import annotations

import json
import threading
from pathlib import Path

_lock = threading.Lock()


def _path() -> Path:
    from app.config import get_settings
    return get_settings().data_dir / "mentor_zones.json"


def load_all() -> dict[str, list[list[float]]]:
    p = _path()
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def get(room_id: int) -> list[tuple[float, float, float, float]]:
    return [tuple(z) for z in load_all().get(str(room_id), [])]


def put(room_id: int, zones: list[list[float]]) -> list[list[float]]:
    clean = []
    for z in zones[:6]:
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in z[:4])
        if x2 - x1 >= 0.02 and y2 - y1 >= 0.02:
            clean.append([round(min(x1, x2), 4), round(min(y1, y2), 4), round(max(x1, x2), 4), round(max(y1, y2), 4)])
    with _lock:
        data = load_all()
        data[str(room_id)] = clean
        _path().parent.mkdir(parents=True, exist_ok=True)
        _path().write_text(json.dumps(data, indent=2))
    return clean
