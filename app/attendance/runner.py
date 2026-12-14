"""Runs the recognition window for a session in a background thread.

One thread per active session. A crash in one runner only affects that
session; the error is stored on the session so the teacher can see it.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from sqlalchemy import select

from app.attendance import service
from app.attendance.processor import AttendanceProcessor, QualityConfig, TrackConfig
from app.config import get_settings
from app.db import new_session
from app.models import ClassSession, SessionStatus, utcnow
from app.vision.engine import FaceEngine, get_face_engine
from app.vision.matcher import Thresholds
from app.vision import overlay
from app.vision.sources import FrameSource, open_frame_source

log = logging.getLogger(__name__)

SourceFactory = Callable[[str, float], FrameSource]


class StartError(Exception):
    pass


class AttendanceRunner(threading.Thread):
    def __init__(self, session_id: int, source: FrameSource, processor: AttendanceProcessor,
                 window_s: float, sample_interval_s: float, camera_source: str = "") -> None:
        super().__init__(name=f"attendance-{session_id}", daemon=True)
        self.session_id = session_id
        self.source = source
        self.processor = processor
        self.window_s = window_s
        self.interval = sample_interval_s
        self.camera_source = camera_source
        self.stop_event = threading.Event()
        self.on_frame = None  # optional hook (frame, FrameReport) e.g. to write an annotated video

    def run(self) -> None:
        # Live camera: the window is wall-clock time. Recorded video: the window is VIDEO time
        # (the first N minutes of the recording), however fast or slow the PC processes it.
        deadline = time.monotonic() + self.window_s
        error: str | None = None
        consecutive_failures = 0
        try:
            while not self.stop_event.is_set():
                if self.source.realtime and time.monotonic() >= deadline:
                    break
                t0 = time.monotonic()
                frame = self.source.next_frame()
                if frame is None:
                    if self.source.exhausted:
                        break
                    self.stop_event.wait(0.2)
                    continue
                t = self.source.timestamp()
                if not self.source.realtime and t > self.window_s:
                    break
                try:
                    rep = self.processor.process_frame(frame, t)
                    overlay.set_overlay(self.camera_source, "attendance", rep.overlay)
                    if self.on_frame is not None:
                        self.on_frame(frame, rep)
                    consecutive_failures = 0
                except Exception as exc:  # keep going through transient model/DB errors
                    consecutive_failures += 1
                    log.exception("frame processing failed")
                    if consecutive_failures >= 10:
                        raise RuntimeError(f"10 consecutive frame failures: {exc}") from exc
                if self.source.realtime:
                    self.stop_event.wait(max(0.0, self.interval - (time.monotonic() - t0)))
        except Exception as exc:
            error = str(exc)
            log.exception("attendance runner %s crashed", self.session_id)
        finally:
            self.source.close()
            overlay.clear(self.camera_source, "attendance")
            src_err = getattr(self.source, "last_error", None)
            self._close_session(error or src_err)

    def _close_session(self, error: str | None) -> None:
        db = new_session()
        try:
            cs = db.get(ClassSession, self.session_id)
            if cs and cs.status == SessionStatus.running:
                cs.status = SessionStatus.reviewing
                cs.attendance_ended_at = utcnow()
                cs.last_error = error
                service.audit(db, "attendance.window_closed", "class_session", cs.id,
                              stopped_early=self.stop_event.is_set(), error=error)
                db.commit()
        finally:
            db.close()


class RunnerManager:
    def __init__(self, source_factory: SourceFactory = open_frame_source,
                 engine_provider: Callable[[], FaceEngine] = get_face_engine) -> None:
        self.source_factory = source_factory
        self.engine_provider = engine_provider
        self._runners: dict[int, AttendanceRunner] = {}
        self._lock = threading.Lock()
        self.on_start = None  # optional hook(runner) before the thread starts (experiments, annotation)

    def is_running(self, session_id: int) -> bool:
        r = self._runners.get(session_id)
        return bool(r and r.is_alive())

    def start(self, session_id: int, window_minutes: float) -> None:
        s = get_settings()
        with self._lock:
            if self.is_running(session_id):
                raise StartError("attendance is already running for this session")
            db = new_session()
            try:
                cs = db.get(ClassSession, session_id)
                if cs is None:
                    raise StartError("session not found")
                if cs.status not in (SessionStatus.scheduled, SessionStatus.reviewing):
                    raise StartError(f"cannot start attendance in status '{cs.status.value}'")
                cam = cs.classroom.camera
                if cs.video_path:
                    from pathlib import Path as _P

                    if not _P(cs.video_path).exists():
                        raise StartError(f"the session's video file was not found: {_P(cs.video_path).name}")
                    source_str = cs.video_path
                elif cam is None or not cam.active:
                    raise StartError("the classroom has no active camera assigned, and the session has no video file")
                else:
                    source_str = cam.source

                engine = self.engine_provider()
                gallery = service.load_gallery(db, cs.course_id, engine.model_name)
                if len(gallery) == 0:
                    raise StartError("no enrolled student in this course has a registered face")

                source = self.source_factory(source_str, s.sample_interval_s)
                processor = AttendanceProcessor(
                    session_id=cs.id,
                    engine=engine,
                    gallery=gallery,
                    thresholds=Thresholds(s.accept_threshold, s.review_threshold, s.min_margin),
                    quality=QualityConfig(s.min_face_px, s.min_det_score, s.min_blur_var),
                    min_hits=s.min_hits,
                    crop_dir=s.private_dir / "review_crops" / f"session_{cs.id}",
                    names={st.id: st.full_name for st in service.enrolled_students(db, cs.course_id)},
                    mode=s.recognition_mode,
                    track=TrackConfig(s.track_accept_threshold, s.track_review_threshold, s.track_accept_margin,
                                      s.track_review_margin, s.track_min_observations),
                    clock_start=cs.recording_started_at if cs.video_path else None,
                )
                runner = AttendanceRunner(cs.id, source, processor, window_minutes * 60, s.sample_interval_s,
                                          camera_source=source_str)

                cs.status = SessionStatus.running
                cs.window_minutes = int(window_minutes)
                cs.attendance_started_at = utcnow()
                cs.attendance_ended_at = None
                cs.last_error = None
                service.audit(db, "attendance.start", "class_session", cs.id,
                              window_minutes=window_minutes, gallery_students=len(gallery), model=engine.model_name)
                db.commit()
            finally:
                db.close()
            self._runners[session_id] = runner
            if self.on_start is not None:
                self.on_start(runner)
            runner.start()

    def stop(self, session_id: int, wait_s: float = 10.0) -> bool:
        r = self._runners.get(session_id)
        if not r or not r.is_alive():
            return False
        r.stop_event.set()
        r.join(timeout=wait_s)
        return True

    def stop_all(self) -> None:
        for sid in list(self._runners):
            self.stop(sid)

    def wait(self, session_id: int, timeout: float | None = None) -> None:
        r = self._runners.get(session_id)
        if r:
            r.join(timeout)


def recover_interrupted_sessions() -> int:
    """After a server restart, sessions left 'running' have no worker. Move them to review."""
    db = new_session()
    try:
        n = 0
        for cs in db.scalars(select(ClassSession).where(ClassSession.status == SessionStatus.running)):
            cs.status = SessionStatus.reviewing
            cs.attendance_ended_at = utcnow()
            cs.last_error = "attendance window interrupted by a server restart"
            n += 1
        db.commit()
        return n
    finally:
        db.close()



def process_photo(session_id: int, image, engine: FaceEngine) -> dict:
    """Take attendance from one uploaded classroom/group photo (or a camera snapshot).

    One deliberate, high-resolution photo replaces the 2-sighting rule (min_hits=1); every other
    rule is the same: thresholds, margin, quality gate, review queue for uncertain faces.
    """
    s = get_settings()
    db = new_session()
    try:
        cs = db.get(ClassSession, session_id)
        if cs is None:
            raise StartError("session not found")
        if cs.status == SessionStatus.finalized:
            raise StartError("session is finalized")
        gallery = service.load_gallery(db, cs.course_id, engine.model_name)
        if len(gallery) == 0:
            raise StartError("no enrolled student in this course has a registered face")
        names = {st.id: st.full_name for st in service.enrolled_students(db, cs.course_id)}
        if cs.status == SessionStatus.scheduled:
            cs.status = SessionStatus.reviewing  # photo attendance without a camera window
            cs.attendance_started_at = cs.attendance_ended_at = utcnow()
        service.audit(db, "attendance.photo", "class_session", cs.id)
        db.commit()
    finally:
        db.close()
    processor = AttendanceProcessor(
        session_id=session_id, engine=engine, gallery=gallery,
        thresholds=Thresholds(s.accept_threshold, s.review_threshold, s.min_margin),
        quality=QualityConfig(s.min_face_px, s.min_det_score, s.min_blur_var),
        min_hits=1, crop_dir=s.private_dir / "review_crops" / f"session_{session_id}", names=names,
        mode="frame")
    rep = processor.process_frame(image)
    return {"faces": rep.faces, "too_small_or_blurry": rep.low_quality, "newly_present": len(rep.newly_present),
            "recognized": len(rep.accepted), "sent_to_review": rep.reviews, "unknown": rep.rejected}
