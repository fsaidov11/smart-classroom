"""Video sources and shared camera ingestion.

Sources: RTSP/HTTP IP cameras, local webcams ("0"), and video files (for testing and for
re-analysing recordings).

CameraHub: one grabber thread per live camera, shared by every agent that uses it, so
attendance, activity analysis and the live view can run on the same classroom camera without
opening three RTSP connections. Each consumer gets its own handle; closing a handle never stops
another agent's stream (failure isolation).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import cv2
import httpx
import numpy as np

from app.dahua import (DSS_SOURCE_PREFIX, DSSClient, DSSError, DSSStreamUnavailable, dss_error_detail,
                       get_dss_client, override_media_address)
from app.config import Settings, get_settings

log = logging.getLogger(__name__)
CAPTURE_TIMEOUT_MS = 5000

# TCP is far more reliable than UDP for RTSP over university networks / Wi-Fi.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
# Native FFmpeg diagnostics may print an input URL. Report camera failures in the app instead.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")


class FrameSource(Protocol):
    realtime: bool  # True: sample by wall-clock time; False: process as fast as possible
    last_error: str | None

    def next_frame(self) -> np.ndarray | None: ...
    def timestamp(self) -> float: ...  # seconds since the source opened (video time for files)
    @property
    def exhausted(self) -> bool: ...
    def close(self) -> None: ...


def mask_source(source: str) -> str:
    """Remove URL passwords, query parameters and fragments from camera metadata."""
    if not source.strip().lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return source
    try:
        url = urlsplit(source.strip())
    except ValueError:
        return "network camera"
    credentials, separator, host = url.netloc.rpartition("@")
    netloc = f"{credentials.partition(':')[0]}:***@{host}" if separator else host
    return urlunsplit((url.scheme, netloc, url.path, "", ""))


def is_file_source(source: str) -> bool:
    return not source.strip().isdigit() and "://" not in source


def _open_capture(source: str) -> cv2.VideoCapture:
    source = source.strip()
    if source.isdigit():
        return cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(source))
    # Fail within ~5 s on a wrong address or a dead camera instead of OpenCV's 30 s default
    # (from the original project's recognition.py).
    return cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, CAPTURE_TIMEOUT_MS,
                             cv2.CAP_PROP_READ_TIMEOUT_MSEC, CAPTURE_TIMEOUT_MS])


def _open_stream(source: str, stream_type: int | None = None, stop: threading.Event | None = None
                 ) -> tuple[cv2.VideoCapture, np.ndarray | None]:
    source = source.strip()
    if not source.startswith(DSS_SOURCE_PREFIX):
        return _open_capture(source), None

    channel_id = source.removeprefix(DSS_SOURCE_PREFIX)
    client = get_dss_client()
    settings = get_settings()
    preferred = settings.dss_stream_type
    stream_types = (preferred, 3 - preferred) if stream_type is None else (stream_type,)
    for selected_type in stream_types:
        if stop is not None and stop.is_set():
            break
        opened = _open_dss_stream_type(client, channel_id, selected_type, settings, stop)
        if opened is not None:
            return opened
    raise DSSStreamUnavailable('No RTSP address supplied by DSS delivered a video frame')


def _open_dss_stream_type(client: DSSClient, channel_id: str, stream_type: int, settings: Settings,
                          stop: threading.Event | None) -> tuple[cv2.VideoCapture, np.ndarray] | None:
    def fresh_addresses() -> list[str]:
        # Several advertised destinations can become identical after a media override.
        return list(dict.fromkeys(override_media_address(url, settings.dss_media_host, settings.dss_media_port)
                                  for url in client.video_addresses(channel_id, stream_type)))

    addresses = fresh_addresses()
    for index in range(len(addresses)):
        if stop is not None and stop.is_set():
            break
        if index:
            # DSS stream tokens are single-use. Request a new one for each capture attempt.
            addresses = fresh_addresses()
            if index >= len(addresses):
                break
        if stop is not None and stop.is_set():
            break
        cap = None
        frame = None
        try:
            cap = _open_capture(addresses[index])
            if cap.isOpened():
                ok, decoded = cap.read()
                if ok and decoded is not None:
                    frame = decoded
                    return cap, frame
        except cv2.error:
            # FFmpeg exceptions can contain the input URL. Try the next DSS address.
            pass
        finally:
            if cap is not None and frame is None:
                cap.release()
    return None


@dataclass(frozen=True)
class _LiveSample:
    frame: np.ndarray
    captured_at: float
    sequence: int
    generation: int


class _Grabber:
    """Background reader that always holds the newest frame of one live camera."""

    def __init__(self, source: str) -> None:
        self.source = source
        self._lock = threading.Lock()
        self._sample: _LiveSample | None = None
        self._sequence = 0
        self._generation = 0
        self._stop = threading.Event()
        self.last_error: str | None = None
        self.started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="camera-grabber", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = None
            try:
                cap, first_frame = _open_stream(self.source, stop=self._stop)
                if not cap.isOpened():
                    self.last_error = "Cannot open camera stream"
                else:
                    self.last_error = None
                    if first_frame is not None and not self._stop.is_set():
                        self._publish(first_frame)
                        backoff = 1.0
                    while not self._stop.is_set():
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            self.last_error = "Camera stopped delivering frames"
                            break
                        self._publish(frame)
                        backoff = 1.0
            except (DSSError, httpx.HTTPError, ValueError) as e:
                self.last_error = dss_error_detail(e)
            except cv2.error:
                self.last_error = "Camera capture or decoding failed"
            finally:
                if cap is not None:
                    cap.release()
                with self._lock:
                    self._sample = None
            if not self._stop.is_set() and self.last_error:
                log.warning("%s. Retrying camera in %.0f s", self.last_error, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)

    def _publish(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        with self._lock:
            if self._sample is None or now - self._sample.captured_at > CAPTURE_TIMEOUT_MS / 1000:
                self._generation += 1
            self._sequence += 1
            self._sample = _LiveSample(frame, now, self._sequence, self._generation)

    def latest(self, max_age_s: float) -> np.ndarray | None:
        sample = self.latest_sample(max_age_s)
        return sample.frame if sample is not None else None

    def latest_sample(self, max_age_s: float, *, after_sequence: int = 0) -> _LiveSample | None:
        with self._lock:
            sample = self._sample
            if sample is None or sample.sequence <= after_sequence or time.monotonic() - sample.captured_at > max_age_s:
                return None
            return replace(sample, frame=sample.frame.copy())

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


class LiveFrameSource:
    realtime = True

    def __init__(self, grabber: _Grabber, on_close=None, max_frame_age_s: float = 2.0, *,
                 unique_frames: bool = False) -> None:
        self._g = grabber
        self._on_close = on_close
        self._max_age = max_frame_age_s
        self._t0 = time.monotonic()
        self._closed = False
        self._unique_frames = unique_frames
        self._sequence = 0
        self._captured_at: float | None = None
        self.generation: int | None = None

    @property
    def last_error(self) -> str | None:
        return self._g.last_error

    def next_frame(self) -> np.ndarray | None:
        if not self._unique_frames:
            return self._g.latest(self._max_age)
        sample = self._g.latest_sample(self._max_age, after_sequence=self._sequence)
        if sample is None:
            return None
        self._sequence = sample.sequence
        self._captured_at = sample.captured_at
        self.generation = sample.generation
        return sample.frame

    def timestamp(self) -> float:
        at = self._captured_at if self._captured_at is not None else time.monotonic()
        return max(0.0, at - self._t0)

    @property
    def exhausted(self) -> bool:
        return False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._on_close:
                self._on_close()


class FileFrameSource:
    """Reads a recorded video, taking one frame per `sample_interval_s` of video time."""

    realtime = False
    last_error = None

    def __init__(self, path: str, sample_interval_s: float) -> None:
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video file {path}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._step = max(1, int(round(self._fps * sample_interval_s)))
        self._index = -1
        self._done = False

    def next_frame(self) -> np.ndarray | None:
        if self._done:
            return None
        for _ in range(self._step - 1 if self._index >= 0 else 0):
            if not self._cap.grab():
                self._done = True
                return None
            self._index += 1
        ok, frame = self._cap.read()
        if not ok:
            self._done = True
            return None
        self._index += 1
        return frame

    def timestamp(self) -> float:
        return max(0, self._index) / self._fps

    @property
    def exhausted(self) -> bool:
        return self._done

    def close(self) -> None:
        self._cap.release()


class ListFrameSource:
    """In-memory frames; used by tests and offline experiments. One frame = one second."""

    realtime = False
    last_error = None

    def __init__(self, frames: list[np.ndarray], step_s: float = 1.0) -> None:
        self._frames = list(frames)
        self._i = -1
        self._step = step_s

    def next_frame(self) -> np.ndarray | None:
        if not self._frames:
            return None
        self._i += 1
        return self._frames.pop(0)

    def timestamp(self) -> float:
        return max(0, self._i) * self._step

    @property
    def exhausted(self) -> bool:
        return not self._frames

    def close(self) -> None:
        pass


class _RecordingFileSource(FileFrameSource):
    """File source that also shares its newest frame with the hub, so the live view works for
    recorded video (demos, re-analysis) as it does for cameras."""

    def __init__(self, path: str, sample_interval_s: float, hub: "CameraHub", consumer: str) -> None:
        super().__init__(path, sample_interval_s)
        self._hub, self._key = hub, (path, consumer)

    def next_frame(self):
        f = super().next_frame()
        if f is not None:
            with self._hub._lock:
                self._hub._file_frames[self._key] = (time.monotonic(), f)
        return f


class CameraHub:
    """Shares one grabber per live camera between all agents; reference counted."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._grabbers: dict[str, _Grabber] = {}
        self._refs: dict[str, Counter[str]] = {}
        self._file_frames: dict[tuple[str, str], tuple[float, np.ndarray]] = {}

    def open(self, source: str, sample_interval_s: float, *, consumer: str = "other") -> FrameSource:
        if is_file_source(source):
            if consumer == "preview":
                return FileFrameSource(source, sample_interval_s)
            return _RecordingFileSource(source, sample_interval_s, self, consumer)
        with self._lock:
            g = self._grabbers.get(source)
            if g is None:
                g = self._grabbers[source] = _Grabber(source)
            self._refs.setdefault(source, Counter())[consumer] += 1
        return LiveFrameSource(g, on_close=lambda: self._release(source, consumer, g),
                               unique_frames=consumer == "exam")

    def _release(self, source: str, consumer: str, grabber: _Grabber) -> None:
        with self._lock:
            if self._grabbers.get(source) is not grabber:
                return
            refs = self._refs[source]
            refs[consumer] -= 1
            if not refs[consumer]:
                del refs[consumer]
            if not refs:
                self._refs.pop(source)
                self._grabbers.pop(source).stop()

    def latest(self, source: str, consumers: Collection[str] | None = None) -> np.ndarray | None:
        """Return a fresh frame opened by an eligible consumer."""
        with self._lock:
            g = self._grabbers.get(source)
            if g and (consumers is None or any(role in self._refs[source] for role in consumers)):
                return g.latest(5.0)
            recent = [value for (path, consumer), value in self._file_frames.items()
                      if path == source and (consumers is None or consumer in consumers)]
            newest = max(recent, key=lambda item: item[0], default=None)
            return newest[1].copy() if newest and time.monotonic() - newest[0] < 10 else None

    def active_sources(self, consumers: Collection[str] | None = None) -> list[str]:
        with self._lock:
            return [source for source, refs in self._refs.items()
                    if consumers is None or any(role in refs for role in consumers)]

    def stop_all(self) -> None:
        with self._lock:
            for g in self._grabbers.values():
                g.stop()
            self._grabbers.clear()
            self._refs.clear()
            self._file_frames.clear()


_hub = CameraHub()


def get_hub() -> CameraHub:
    return _hub


def open_frame_source(source: str, sample_interval_s: float, *, consumer: str = "other") -> FrameSource:
    return _hub.open(source, sample_interval_s, consumer=consumer)


def probe_source(source: str, timeout_s: float = 8.0, *, stream_type: int | None = None) -> dict:
    """Camera health check: can we open the stream and read a frame?"""
    t0 = time.monotonic()
    try:
        cap, frame = _open_stream(source, stream_type=stream_type)
    except DSSStreamUnavailable as e:
        return {"ok": False, "error": str(e), "elapsed_s": round(time.monotonic() - t0, 2)}
    except ValueError:
        return {"ok": False, "error": "Invalid DSS media endpoint configuration",
                "elapsed_s": round(time.monotonic() - t0, 2)}
    except cv2.error:
        return {"ok": False, "error": "Camera capture or decoding failed", "elapsed_s": round(time.monotonic() - t0, 2)}
    try:
        if not cap.isOpened():
            return {"ok": False, "error": "cannot open stream", "elapsed_s": round(time.monotonic() - t0, 2)}
        while frame is None and time.monotonic() - t0 < timeout_s:
            ok, decoded = cap.read()
            if ok:
                frame = decoded
        if frame is None:
            return {"ok": False, "error": "no frame received", "elapsed_s": round(time.monotonic() - t0, 2)}
        h, w = frame.shape[:2]
        note = "Resolution below 1280x720: faces beyond the first rows may be too small." if w < 1280 else None
        return {"ok": True, "width": w, "height": h, "note": note, "elapsed_s": round(time.monotonic() - t0, 2)}
    except cv2.error:
        return {"ok": False, "error": "Camera capture or decoding failed", "elapsed_s": round(time.monotonic() - t0, 2)}
    finally:
        cap.release()
