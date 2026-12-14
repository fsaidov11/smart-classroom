"""Common machinery for camera-driven agents (activity analysis, exam monitoring).

Each run is one daemon thread with its own frame source handle and its own error handling, so a
crash, a camera fault or a slow model in one agent cannot stop another agent or the API.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import AgentEvent
from app.vision.sources import FrameSource

log = logging.getLogger(__name__)


def emit_event(db: Session, agent: str, type_: str, key: str, payload: dict) -> bool:
    """Record an agent event once. Returns False if an event with this key already exists."""
    try:
        with db.begin_nested():
            db.add(AgentEvent(agent=agent, type=type_, key=key, payload=json.dumps(payload, default=str)))
        return True
    except IntegrityError:
        return False


class FrameLoop(threading.Thread):
    """Samples frames until stopped, the deadline passes, or a video file ends.

    step(frame, t) is called per sample; finish(error) exactly once at the end.
    """

    def __init__(self, name: str, source: FrameSource, interval_s: float, max_s: float,
                 step: Callable, finish: Callable[[str | None, bool], None], max_consecutive_failures: int = 10) -> None:
        super().__init__(name=name, daemon=True)
        self.source = source
        self.interval = interval_s
        self.max_s = max_s
        self.step = step
        self.finish = finish
        self.max_failures = max_consecutive_failures
        self.stop_event = threading.Event()

    def run(self) -> None:
        self.started = time.monotonic()  # the end is started + max_s, so max_s can grow while it runs
        error: str | None = None
        failures = 0
        try:
            while not self.stop_event.is_set() and time.monotonic() < self.started + self.max_s:
                t0 = time.monotonic()
                frame = self.source.next_frame()
                if frame is None:
                    if self.source.exhausted:
                        break
                    self.stop_event.wait(0.2)
                    continue
                if not self.source.realtime and self.source.timestamp() > self.max_s:
                    break  # recorded video longer than the requested duration
                try:
                    self.step(frame, self.source.timestamp())
                    failures = 0
                except Exception as exc:
                    failures += 1
                    log.exception("%s: frame failed", self.name)
                    if failures >= self.max_failures:
                        raise RuntimeError(f"{failures} consecutive frame failures: {exc}") from exc
                if self.source.realtime:
                    self.stop_event.wait(max(0.0, self.interval - (time.monotonic() - t0)))
        except Exception as exc:
            error = str(exc)
            log.exception("%s crashed", self.name)
        finally:
            self.source.close()
            try:
                self.finish(error or self.source.last_error, self.stop_event.is_set())
            except Exception:
                log.exception("%s: finish failed", self.name)


class LoopRegistry:
    """Keeps track of running loops by key, e.g. ('activity', session_id)."""

    def __init__(self) -> None:
        self._loops: dict[tuple, FrameLoop] = {}
        self._lock = threading.Lock()

    def running(self, key: tuple) -> bool:
        lp = self._loops.get(key)
        return bool(lp and lp.is_alive())

    def source_error(self, key: tuple) -> str | None:
        loop = self._loops.get(key)
        return loop.source.last_error if loop and loop.is_alive() else None

    def start(self, key: tuple, loop: FrameLoop) -> None:
        with self._lock:
            if self.running(key):
                raise RuntimeError("already running")
            self._loops[key] = loop
            loop.start()

    def stop(self, key: tuple, wait_s: float = 15.0) -> bool:
        lp = self._loops.get(key)
        if not lp or not lp.is_alive():
            return False
        lp.stop_event.set()
        lp.join(wait_s)
        return True

    def wait(self, key: tuple, timeout: float | None = None) -> None:
        lp = self._loops.get(key)
        if lp:
            lp.join(timeout)

    def stop_all(self) -> None:
        for k in list(self._loops):
            self.stop(k)
