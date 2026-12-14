"""Short evidence clips (MP4 + GIF) around an alert.

A ring buffer keeps the last few seconds of annotated frames. When an alert fires, the clip
window is [alert - pre, alert + post]; once the 'post' part has been captured the clip is encoded
off-thread and the alert row is updated with the file paths.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class _Pending:
    alert_id: int
    t0: float
    t1: float
    out_stem: Path


def _shrink(frame: np.ndarray, max_w: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_w:
        return frame
    return cv2.resize(frame, (max_w, max(2, int(h * max_w / w) // 2 * 2)), interpolation=cv2.INTER_AREA)


def encode_clip(frames: list[np.ndarray], fps: float, stem: Path) -> tuple[str | None, str | None]:
    """Write stem.mp4 (H.264 when ffmpeg exists) and stem.gif. Returns (mp4, gif) paths or None."""
    if not frames:
        return None, None
    stem.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    w2, h2 = w // 2 * 2, h // 2 * 2
    frames = [f[:h2, :w2] for f in frames]
    mp4, gif = stem.with_suffix(".mp4"), stem.with_suffix(".gif")
    ffmpeg = shutil.which("ffmpeg")
    ok_mp4 = ok_gif = False
    if ffmpeg:
        # Frames are sampled at ~2/s; play at the same speed so the clip is real time, and
        # interpolate nothing (honest evidence). 'minterpolate' would invent motion.
        try:
            p = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}",
                 "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                 "-crf", "26", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
            for f in frames:
                p.stdin.write(np.ascontiguousarray(f).tobytes())
            p.stdin.close()
            ok_mp4 = p.wait(timeout=120) == 0
        except Exception:
            log.exception("ffmpeg mp4 failed")
    if not ok_mp4:
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
        for f in frames:
            vw.write(f)
        vw.release()
        ok_mp4 = mp4.exists() and mp4.stat().st_size > 0
    try:
        from PIL import Image
        small = [_shrink(f, 640) for f in frames]
        imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=128, method=Image.Quantize.FASTOCTREE)
                for f in small]
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=False)
        ok_gif = True
    except Exception:
        log.exception("gif failed")
    return (str(mp4) if ok_mp4 else None), (str(gif) if ok_gif else None)


class ClipRecorder:
    def __init__(self, pre_s: float, post_s: float, fps: float, out_dir: Path, max_width: int,
                 on_done) -> None:
        self.pre, self.post, self.fps = pre_s, post_s, max(0.5, fps)
        self.out_dir = out_dir
        self.max_width = max_width
        self.on_done = on_done  # (alert_id, mp4_path, gif_path)
        self._buf: deque[tuple[float, np.ndarray]] = deque()
        self._pending: list[_Pending] = []
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def push(self, t: float, annotated: np.ndarray) -> None:
        small = _shrink(annotated, self.max_width)
        with self._lock:
            self._buf.append((t, small))
            horizon = t - (self.pre + self.post + 30.0)  # long events extend a clip up to 30 s
            while self._buf and self._buf[0][0] < horizon:
                self._buf.popleft()
            due = [p for p in self._pending if t >= p.t1]
            self._pending = [p for p in self._pending if t < p.t1]
            jobs = [(p, [f.copy() for ts, f in self._buf if p.t0 <= ts <= p.t1]) for p in due]
        for p, frames in jobs:
            self._spawn(p, frames)

    def request(self, alert_id: int, t: float, stem_name: str) -> None:
        with self._lock:
            self._pending.append(_Pending(alert_id, max(0.0, t - self.pre), t + self.post, self.out_dir / stem_name))

    def flush(self) -> None:
        """Run end of video / monitoring: encode what is pending with the frames we have."""
        with self._lock:
            jobs = [(p, [f.copy() for ts, f in self._buf if ts >= p.t0]) for p in self._pending]
            self._pending = []
        for p, frames in jobs:
            self._spawn(p, frames)
        for th in self._threads:
            th.join(timeout=120)

    def _spawn(self, p: _Pending, frames: list[np.ndarray]) -> None:
        def work():
            try:
                mp4, gif = encode_clip(frames, self.fps, p.out_stem)
                self.on_done(p.alert_id, mp4, gif)
            except Exception:
                log.exception("clip for alert %s failed", p.alert_id)

        th = threading.Thread(target=work, daemon=True, name=f"clip-{p.alert_id}")
        self._threads = [t for t in self._threads if t.is_alive()] + [th]
        th.start()
