"""Annotated output videos: the sampled frames an agent analysed, with its boxes and labels.

Written at the agents' sampling rate (e.g. 1 frame per second), downscaled to at most 1280 px
wide. OpenCV writes MPEG-4 Part 2 everywhere (Windows included); when ffmpeg is on PATH the file
is converted to H.264 afterwards so browsers can play it.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from app.vision.overlay import COLORS

log = logging.getLogger(__name__)


def fmt_offset(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


class AnnotatedVideoWriter:
    def __init__(self, path: Path, fps: float, max_width: int = 1280, title: str = "",
                 clock_start: datetime | None = None, show_labels: bool = True) -> None:
        self.path = Path(path)
        self.fps = max(0.2, fps)
        self.max_width = max_width
        self.title = title
        # Naive times come from the database and are UTC: show them in the server's local time.
        if clock_start is not None and clock_start.tzinfo is None:
            clock_start = clock_start.replace(tzinfo=timezone.utc).astimezone()
        self.clock_start = clock_start
        self.show_labels = show_labels
        self._w: cv2.VideoWriter | None = None
        self._scale = 1.0
        self.frames = 0

    def _open(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        self._scale = min(1.0, self.max_width / w)
        self._size = (int(w * self._scale) // 2 * 2, int(h * self._scale) // 2 * 2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._raw = self.path.with_suffix(".raw.mp4")
        self._w = cv2.VideoWriter(str(self._raw), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self._size)

    def write(self, frame: np.ndarray, t: float, items: list[tuple[tuple, str, str]],
              status: str = "") -> None:
        """items: (box x1,y1,x2,y2 in frame pixels, label, colour name)."""
        if self._w is None:
            self._open(frame)
        s = self._scale
        img = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
        for box, label, colour in items:
            c = COLORS.get(colour, COLORS["grey"])
            p1, p2 = (int(box[0] * s), int(box[1] * s)), (int(box[2] * s), int(box[3] * s))
            cv2.rectangle(img, p1, p2, c, 2)
            if label and self.show_labels:
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                y = max(th + 6, p1[1])
                cv2.rectangle(img, (p1[0], y - th - 6), (p1[0] + tw + 6, y), c, -1)
                cv2.putText(img, label, (p1[0] + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
        clock = ""
        if self.clock_start is not None:
            clock = "  " + (self.clock_start + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
        bar = f"{self.title}  t={fmt_offset(t)}{clock}  {status}".strip()
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (30, 30, 30), -1)
        cv2.putText(img, bar, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        self._w.write(img)
        self.frames += 1

    def close(self) -> Path | None:
        if self._w is None:
            return None
        self._w.release()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(self._raw), "-c:v", "libx264", "-preset", "veryfast",
                                "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                               capture_output=True)
            if r.returncode == 0:
                self._raw.unlink(missing_ok=True)
                return self.path
            log.warning("ffmpeg conversion failed, keeping MPEG-4 file: %s", r.stderr[-300:])
        self._raw.replace(self.path)
        return self.path
