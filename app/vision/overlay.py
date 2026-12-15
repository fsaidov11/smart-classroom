"""Latest boxes drawn by each agent per camera, for the live view. In-memory only, never stored."""
import threading
import time

import cv2
import numpy as np

_lock = threading.Lock()
_overlays: dict[str, dict[str, tuple[float, list]]] = {}  # source -> agent -> (time, items)

COLORS = {"green": (80, 175, 76), "amber": (0, 190, 255), "grey": (170, 170, 170), "red": (60, 60, 220),
          "blue": (200, 140, 60)}


def set_overlay(source: str, agent: str, items: list[tuple[tuple, str, str]]) -> None:
    """items: (box x1,y1,x2,y2), label, colour name."""
    with _lock:
        _overlays.setdefault(source, {})[agent] = (time.monotonic(), items)


def clear(source: str, agent: str) -> None:
    with _lock:
        _overlays.get(source, {}).pop(agent, None)


def draw(source: str, frame: np.ndarray, agents: set[str], max_age_s: float = 6.0) -> np.ndarray:
    """Draw the boxes of the given agents only."""
    now = time.monotonic()
    with _lock:
        items = [item for agent, (created_at, layer) in _overlays.get(source, {}).items()
                 if agent in agents and now - created_at <= max_age_s for item in layer]
    return draw_items(frame, items)


def draw_items(frame: np.ndarray, items: list[tuple[tuple, str, str]]) -> np.ndarray:
    """Annotate a copy of a frame with its own detection boxes."""
    img = frame.copy()
    scale = max(1.0, img.shape[1] / 1280)
    for box, label, color in items:
        c = COLORS.get(color, COLORS["grey"])
        p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
        cv2.rectangle(img, p1, p2, c, max(2, int(2 * scale)))
        if label:  # small, tight tag on the box's top edge (inside the box when it would leave the picture)
            fs, thick = 0.4 * scale, max(1, round(scale * 0.8))
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
            pad = max(2, int(3 * scale))
            top = p1[1] - th - 2 * pad if p1[1] - th - 2 * pad >= 0 else p1[1]
            cv2.rectangle(img, (p1[0], top), (p1[0] + tw + 2 * pad, top + th + 2 * pad), c, -1)
            cv2.putText(img, label, (p1[0] + pad, top + pad + th), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                        thick, cv2.LINE_AA)
    return img


def encode_preview(frame: np.ndarray) -> bytes | None:
    if frame.shape[1] > 1280:
        frame = cv2.resize(frame, (1280, max(1, frame.shape[0] * 1280 // frame.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else None
