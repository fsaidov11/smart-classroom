"""Full exam recording: the camera's own stream, copied as it is (no re-encoding, ~no CPU), for review later and
for future updates such as training the phone detector on DII footage.

ffmpeg copies the main stream into 10-minute pieces under data/private/recordings/exam_<id>/. The pieces are
fragmented MP4, so a piece cut short by a crash or a power loss still plays. If the camera drops, the recorder
asks DSS for a fresh address (its tokens are single-use) and starts a new piece. It stops when the disk gets low.
Sound is kept (AAC); a lesson records sound only, for its notes.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

SEGMENT_S = 600


def recordings_dir() -> Path:
    from app.config import get_settings
    return get_settings().private_dir / "recordings"


def exam_dir(exam_id: int, kind: str = "exam") -> Path:
    return recordings_dir() / f"{kind}_{exam_id}"


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def _stream_url(source: str) -> str | None:
    """A playable address for the camera: DSS gives a fresh single-use RTSP address each time."""
    from app.config import get_settings
    from app.dahua import DSS_SOURCE_PREFIX, get_dss_client, override_media_address
    source = source.strip()
    if not source.startswith(DSS_SOURCE_PREFIX):
        return source if source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")) else None
    s = get_settings()
    channel = source.removeprefix(DSS_SOURCE_PREFIX)
    urls = get_dss_client().video_addresses(channel, s.dss_stream_type)
    return override_media_address(urls[0], s.dss_media_host, s.dss_media_port) if urls else None


class ExamRecorder:
    def __init__(self, exam_id: int, source: str, *, min_free_gb: float = 10.0, ffmpeg: str = "ffmpeg",
                 kind: str = "exam", audio_only: bool = False) -> None:
        """kind "exam": video + sound; kind "class" with audio_only: sound only (~20 MB an hour), for the notes."""
        self.exam_id, self.source, self.min_free_gb, self.ffmpeg = exam_id, source, min_free_gb, ffmpeg
        self.kind, self.audio_only = kind, audio_only
        self.out = exam_dir(exam_id, kind)
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self.last_error: str | None = None
        self._thread = threading.Thread(target=self._run, name=f"exam-record-{exam_id}", daemon=True)

    def start(self) -> "ExamRecorder":
        self.out.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def _cmd(self, url: str) -> list[str]:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rtsp = ["-rtsp_transport", "tcp"] if url.lower().startswith(("rtsp://", "rtsps://")) else []
        # the cameras send G.711 sound at 8 kHz, which MP4 cannot hold: it becomes AAC (cheap); video is copied
        streams = (["-map", "0:a:0", "-vn"] if self.audio_only else ["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy"])
        ext = "m4a" if self.audio_only else "mp4"
        return [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                *rtsp, "-i", url, *streams, "-c:a", "aac", "-b:a", "48k", "-ar", "16000",
                "-f", "segment", "-segment_time", str(SEGMENT_S), "-reset_timestamps", "1",
                "-segment_format", "mp4",
                "-segment_format_options", "movflags=+frag_keyframe+empty_moov+default_base_moof",
                str(self.out / f"{self.kind}_{self.exam_id}_{stamp}_%03d.{ext}")]

    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            if free_gb(self.out) < self.min_free_gb:
                self.last_error = f"Recording stopped: less than {self.min_free_gb:.0f} GB free on the disk"
                log.warning("exam %s: %s", self.exam_id, self.last_error)
                return
            try:
                url = _stream_url(self.source)
            except Exception as exc:  # DSS down: try again
                url, self.last_error = None, f"Camera address not available ({type(exc).__name__})"
            if not url:
                self._stop.wait(backoff); backoff = min(backoff * 2, 30); continue
            started = time.monotonic()
            try:
                proc = subprocess.Popen(self._cmd(url), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
                self._proc = proc
            except OSError as exc:
                self.last_error = f"ffmpeg could not start ({exc.__class__.__name__})"
                log.warning("exam %s: %s", self.exam_id, self.last_error)
                return
            while proc.poll() is None and not self._stop.is_set():
                self._stop.wait(5)
                if free_gb(self.out) < self.min_free_gb:
                    self.last_error = f"Recording stopped: less than {self.min_free_gb:.0f} GB free on the disk"
                    self._stop.set()
            self._end_proc()
            if not self._stop.is_set():  # the camera dropped: new address, new piece
                self.last_error = "Camera stream dropped; recording again"
                backoff = 2.0 if time.monotonic() - started > 60 else min(backoff * 2, 30)
                self._stop.wait(backoff)

    def _end_proc(self) -> None:
        p, self._proc = self._proc, None
        if p is None:
            return
        if p.poll() is None:
            try:
                p.stdin.write(b"q"); p.stdin.flush()  # ffmpeg closes the piece cleanly
            except (OSError, ValueError):
                pass
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()

    def stop(self) -> None:
        self._stop.set()
        self._end_proc()
        self._thread.join(timeout=20)


def list_recordings(exam_id: int, kind: str = "exam") -> list[dict]:
    d = exam_dir(exam_id, kind)
    if not d.exists():
        return []
    out = []
    for f in sorted([*d.glob("*.mp4"), *d.glob("*.m4a")]):
        st = f.stat()
        if st.st_size < 1024:
            continue
        out.append({"name": f.name, "size_mb": round(st.st_size / 1e6, 1),
                    "modified": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()})
    return out


def purge_old_recordings(keep_days: int) -> int:
    """Delete exam recordings older than keep_days; returns how many folders were removed."""
    root = recordings_dir()
    if not root.exists():
        return 0
    cutoff = time.time() - keep_days * 86400
    n = 0
    for d in [*root.glob("exam_*"), *root.glob("class_*")]:
        files = list(d.glob("*"))
        newest = max((f.stat().st_mtime for f in files), default=d.stat().st_mtime)
        if newest < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n
