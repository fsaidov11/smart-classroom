"""Classroom activity agent: start/stop a run for a class session, store windows, build reports."""
from __future__ import annotations

import json
import threading
from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from pathlib import Path

from app.agents.activity.analysis import INDICATOR_STATUS, LIMITATIONS, ActivityAggregator, ActivityConfig, summarize
from app.agents.activity.ratings import BehaviourRater
from app.vision.annotate import AnnotatedVideoWriter
from app.agents.base import FrameLoop, LoopRegistry, emit_event
from app.attendance.service import audit
from app.config import get_settings
from app.db import new_session
from app.models import ActivityRun, ActivityWindow, ClassSession, RunStatus, utcnow
from app.vision import overlay
from app.vision.observe import FrameObservation, Observer
from app.vision.sources import FrameSource


class ActivityError(Exception):
    pass


def _activity_overlay(obs: FrameObservation) -> list:
    items = []
    for p in obs.persons:
        tags = []
        if p.phone:
            tags.append("phone")
        if p.hand_raised:
            tags.append("hand up")
        if p.standing:
            tags.append("standing?")
        if not p.face_visible:
            tags.append("face hidden")
        colour = "red" if p.phone else "blue" if p.hand_raised else "green" if p.face_visible else "grey"
        items.append((p.box, " ".join([f"#{p.track_id}", *tags]), colour))
    for ph in obs.phones:
        items.append((ph.box, "", "red"))
    return items


class ActivityAgent:
    def __init__(self, registry: LoopRegistry, source_factory: Callable[[str, float], FrameSource],
                 observer_factory: Callable[[], Observer]) -> None:
        self.registry = registry
        self.source_factory = source_factory
        self.observer_factory = observer_factory
        self.latest: dict[int, FrameObservation] = {}  # session_id -> last observation (live view)
        self.raters: dict[int, tuple] = {}  # session_id -> (BehaviourRater, IdentityBook) while running
        self._lock = threading.Lock()

    def start(self, session_id: int, minutes: float, window_s: int, annotated_video: bool = False,
              door_zones: list[tuple[float, float, float, float]] | None = None) -> int:
        s = get_settings()
        key = ("activity", session_id)
        db = new_session()
        try:
            cs = db.get(ClassSession, session_id)
            if cs is None:
                raise ActivityError("session not found")
            if self.registry.running(key):
                raise ActivityError("classroom activity analysis is already running for this session")
            source_str, label = resolve_source(cs.video_path, cs.classroom.camera, ActivityError)
            gallery, names = _course_roster(db, cs.course_id)
            try:
                observer = self.observer_factory(embed=gallery is not None)
            except TypeError:  # a factory without options (tests)
                observer = self.observer_factory()
            if door_zones and hasattr(observer, "door_zones"):
                observer.door_zones = list(door_zones)
            source = self.source_factory(source_str, s.activity_sample_interval_s)
            run = ActivityRun(session_id=session_id, window_s=window_s, pose_enabled=observer.pose is not None,
                              source=label)
            db.add(run)
            db.flush()
            if annotated_video:
                run.annotated_video_path = str(s.private_dir / "annotated" / f"activity_run_{run.id}.mp4")
            audit(db, "activity.start", "class_session", session_id, minutes=minutes, window_s=window_s,
                  source=label, annotated_video=annotated_video)
            db.commit()
            run_id, cam_source, video_out = run.id, source_str, run.annotated_video_path
            record_audio = (s.class_record_audio and not cs.video_path
                            and source_str.strip().lower().startswith(("dss://", "rtsp://", "rtsps://")))
            clock = cs.recording_started_at if cs.video_path else None
        finally:
            db.close()
        writer = AnnotatedVideoWriter(Path(video_out), 1 / s.activity_sample_interval_s, title="Classroom activity",
                                      clock_start=clock) if video_out else None

        agg = ActivityAggregator(ActivityConfig(
            window_s=window_s, facing_front_max_yaw=s.facing_front_max_yaw,
            head_down_pitch_drop=s.head_down_pitch_drop, min_consecutive=s.min_consecutive_samples))
        # a general class is rated, not judged: time per student, no cheating events
        from app.proctor.identity import IdentityBook
        book = IdentityBook(gallery, names, accept=s.exam_identity_accept, margin=s.exam_identity_margin,
                            min_faces=s.exam_identity_min_faces, min_px=s.exam_identity_min_px)
        rater = BehaviourRater(s.facing_front_max_yaw, s.head_down_pitch_drop)
        self.raters[session_id] = (rater, book)

        def step(frame, t):
            obs = observer.observe(frame, t)
            book.update(obs, frame)
            rater.add(obs)
            self.latest[session_id] = obs
            items = _activity_overlay(obs)
            overlay.set_overlay(cam_source, "activity", items)
            if writer is not None:
                writer.write(frame, t, items, f"people {len(obs.persons)}")
            done = agg.add(obs)
            self._save(run_id, session_id, done, samples=1, ratings=rater.results(book) if done is not None else None)

        audio_rec = None
        if record_audio:  # the lesson's sound, for its notes (app/agents/activity/notes.py)
            from app.proctor.recording import ExamRecorder
            audio_rec = ExamRecorder(session_id, cam_source, kind="class", audio_only=True,
                                     min_free_gb=s.exam_recording_min_free_gb).start()

        def finish(error, stopped):
            if audio_rec is not None:
                audio_rec.stop()
                if s.class_auto_notes:
                    from app.agents.activity.notes import WORKER, lesson_audio_files
                    if lesson_audio_files(session_id):
                        WORKER.submit(session_id)
            self._save(run_id, session_id, agg.flush(), samples=0, ratings=rater.results(book))
            self.raters.pop(session_id, None)
            if writer is not None:
                writer.close()
            episodes = [e for ep in agg.episodes.values() for e in ep.flush()]
            db2 = new_session()
            try:
                run = db2.get(ActivityRun, run_id)
                run.episodes = json.dumps(sorted(episodes, key=lambda e: e["start_s"]))
                run.status = RunStatus.failed if error and run.samples == 0 else RunStatus.finished
                run.ended_at = utcnow()
                run.last_error = error
                db2.commit()
            finally:
                db2.close()
            self.latest.pop(session_id, None)
            overlay.clear(cam_source, "activity")

        loop = FrameLoop(f"activity-{session_id}", source, s.activity_sample_interval_s, minutes * 60, step, finish)
        self.registry.start(key, loop)
        return run_id

    def _save(self, run_id: int, session_id: int, window, samples: int, ratings: list | None = None) -> None:
        db = new_session()
        try:
            run = db.get(ActivityRun, run_id)
            run.samples += samples
            if ratings is not None:
                run.ratings = json.dumps(ratings)
            if window is not None:
                db.add(ActivityWindow(run_id=run_id, start_s=window.start_s, end_s=window.end_s,
                                      data=json.dumps(window.as_dict())))
                emit_event(db, "activity", "activity.window",
                           f"activity:window:run={run_id}:start={window.start_s}",
                           {"session_id": session_id, "run_id": run_id, **window.as_dict()})
            db.commit()
        finally:
            db.close()

    def stop(self, session_id: int) -> bool:
        return self.registry.stop(("activity", session_id))

    def running(self, session_id: int) -> bool:
        return self.registry.running(("activity", session_id))


def activity_report(db: Session, session_id: int, running: bool) -> dict:
    runs = list(db.scalars(select(ActivityRun).where(ActivityRun.session_id == session_id).order_by(ActivityRun.id)))
    out_runs = []
    for r in runs:
        windows = [json.loads(w.data) for w in db.scalars(
            select(ActivityWindow).where(ActivityWindow.run_id == r.id).order_by(ActivityWindow.start_s))]
        out_runs.append({
            "run_id": r.id, "status": r.status.value, "started_at": r.started_at, "ended_at": r.ended_at,
            "samples": r.samples, "window_s": r.window_s, "pose_enabled": r.pose_enabled,
            "last_error": r.last_error, "summary": summarize(windows), "windows": windows,
            "episodes": json.loads(r.episodes) if r.episodes else [],
            "source": r.source, "video_path": r.annotated_video_path,
            "ratings": json.loads(r.ratings) if r.ratings else [],
            "has_video": bool(r.annotated_video_path and Path(r.annotated_video_path).exists()),
        })
    return {"session_id": session_id, "running": running, "runs": out_runs, "limitations": LIMITATIONS,
            "indicator_status": INDICATOR_STATUS}


def _course_roster(db: Session, course_id: int | None):
    """Reference faces and names of the course's students, to name people in the ratings."""
    if course_id is None:
        return None, {}
    try:
        from app.attendance.service import enrolled_students, load_gallery
        from app.vision.engine import get_face_engine
        gallery = load_gallery(db, course_id, get_face_engine().model_name)
        names = {st.id: st.full_name for st in enrolled_students(db, course_id)}
        return (gallery if len(gallery) else None), names
    except Exception:  # face engine missing: ratings stay anonymous
        return None, {}


def resolve_source(video_path: str | None, camera, error_cls) -> tuple[str, str]:
    """A recorded video set on the session wins over the classroom's live camera."""
    if video_path:
        if not Path(video_path).exists():
            raise error_cls(f"the video file was not found: {Path(video_path).name}")
        return video_path, "video: " + Path(video_path).name
    if camera is None or not camera.active:
        raise error_cls("the classroom has no active camera assigned, and no video file was given")
    return camera.source, "camera: " + camera.name
