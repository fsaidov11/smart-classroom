"""Exam invigilator agent: monitoring runs, alert storage, evidence handling, supervisor review."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.activity.service import resolve_source
from app.agents.base import FrameLoop, LoopRegistry, emit_event
from app.agents.exam.rules import AlertCandidate, ExamRuleEngine, ExamRules
from app.attendance.service import audit
from app.config import get_settings
from app.db import new_session
from app.models import AlertStatus, ExamAlert, ExamParticipant, ExamSession, ExamStatus, Student, utcnow
from app.proctor.bus import bus
from app.proctor.clips import ClipRecorder
from app.proctor.engine import ProctorEngine
from app.proctor.identity import IdentityBook
from app.proctor.policy import EVENT_TYPES, ProctorPolicy
from app.vision import overlay
from app.vision.annotate import AnnotatedVideoWriter
from app.vision.observe import FrameObservation, Observer
from app.vision.sources import FrameSource

log = logging.getLogger(__name__)

ALERT_LABELS = {k: v[3] for k, v in EVENT_TYPES.items()}
_LEGACY_LABELS = {
    "phone_visible": "Phone visible",
    "extra_person": "More people than expected",
    "restricted_zone": "Person in restricted area",
    "repeated_head_turns": "Repeated head turns",
    "close_interaction": "Neighbours close, facing each other",
}


ALERT_LABELS = {**_LEGACY_LABELS, **ALERT_LABELS}



def short_label(label: str | None, track_id) -> str:
    """Compact tag above a student: "#3" for an unknown person, "Karimov D." for a known one."""
    if not label or label.startswith("Unknown"):
        return f"#{track_id}"
    parts = label.split()
    return parts[0] + (f" {parts[1][0]}." if len(parts) > 1 and parts[1] else "")

class ExamError(Exception):
    pass


class ExamModelError(ExamError):
    pass


def evidence_dir() -> Path:
    s = get_settings()
    return s.private_dir / s.evidence_dir_name


def save_evidence(frame, cand: AlertCandidate, exam_id: int) -> str:
    """Store the frame with the relevant boxes drawn, cropped to the area around them."""
    img = frame.copy()
    h, w = img.shape[:2]
    for b in cand.boxes:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 255), 3)
    xs = [v for b in cand.boxes for v in (b[0], b[2])]
    ys = [v for b in cand.boxes for v in (b[1], b[3])]
    pad = max(80, int(0.15 * max(w, h)))
    x1, y1 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    x2, y2 = min(w, int(max(xs)) + pad), min(h, int(max(ys)) + pad)
    crop = img[y1:y2, x1:x2]
    d = evidence_dir() / f"exam_{exam_id}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(path)


def _stamp(img: np.ndarray, t: float, clock, people: int, alerts: str) -> None:
    """Burn video time (and the recording clock) into the evidence frame."""
    h, w = img.shape[:2]
    scale = max(1.0, w / 1280)
    text = f"{int(t // 60):02d}:{int(t % 60):02d}"
    if clock is not None:
        text += "  " + (clock + timedelta(seconds=t)).strftime("%H:%M:%S")
    text += f"  people {people}"
    cv2.rectangle(img, (0, h - int(30 * scale)), (w, h), (20, 20, 20), -1)
    cv2.putText(img, text + (f"   ALERT: {alerts}" if alerts else ""), (int(8 * scale), h - int(9 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255) if not alerts else (80, 200, 255), max(1, int(scale)),
                cv2.LINE_AA)


def alert_payload(a: ExamAlert) -> dict:
    return {
        "id": a.id, "exam_id": a.exam_id, "type": a.type, "label": ALERT_LABELS.get(a.type, a.type),
        "video_time_s": a.video_time_s, "occurred_at": a.occurred_at.isoformat() if a.occurred_at else None,
        "confidence": a.confidence, "description": a.description, "status": a.status.value,
        "student_id": a.student_id, "track_id": a.track_id, "person": a.person_label, "category": a.category,
        "severity": a.severity, "weight": a.weight, "duration_s": a.duration_s,
        "has_evidence": bool(a.evidence_path), "has_clip": bool(a.clip_path), "has_gif": bool(a.gif_path),
    }


def save_participants(db: Session, exam_id: int, engine: ProctorEngine) -> None:
    sc = engine.scores()
    rows = engine.snapshot(None)
    by_label = {r["label"]: r for r in rows}
    out_dir = evidence_dir() / f"exam_{exam_id}" / "faces"
    labels: dict[str, dict] = {}
    for tid in engine.first_seen:
        if tid in engine.staff_tracks:
            continue
        ident = engine.book.identity(tid)
        key = ("s", ident.student_id) if ident.student_id is not None else ("t", tid)
        score, n = sc.get(key, (0.0, 0))
        lab = labels.setdefault(ident.label(), {"student_id": ident.student_id, "source": ident.source,
                                                "score": ident.score, "first": engine.first_seen[tid],
                                                "last": engine.last_seen.get(tid, 0.0), "tid": tid,
                                                "ev": n, "sc": score})
        lab["first"], lab["last"] = min(lab["first"], engine.first_seen[tid]), max(lab["last"], engine.last_seen.get(tid, 0.0))
    for label, d in labels.items():
        crop = engine.book.face_crop(d["tid"])
        face_path = None
        if crop is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            face_path = str(out_dir / f"{uuid.uuid4().hex}.jpg")
            cv2.imwrite(face_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        row = db.scalar(select(ExamParticipant).where(ExamParticipant.exam_id == exam_id, ExamParticipant.label == label))
        if row is None:
            row = ExamParticipant(exam_id=exam_id, label=label)
            db.add(row)
        row.student_id, row.identity_source, row.identity_score = d["student_id"], d["source"], round(d["score"], 3)
        row.score, row.level, row.events = d["sc"], engine.level(d["sc"]), d["ev"]
        row.first_seen_s, row.last_seen_s = round(d["first"], 1), round(d["last"], 1)
        row.face_path = face_path or row.face_path


class ExamAgent:
    def __init__(self, registry: LoopRegistry, source_factory: Callable[[str, float], FrameSource],
                 observer_factory: Callable[[], Observer], *,
                 detail_observer_factory: Callable[[], Observer] | None = None) -> None:
        self.registry = registry
        self.source_factory = source_factory
        self.observer_factory = observer_factory
        self.detail_observer_factory = detail_observer_factory
        self.latest: dict[int, FrameObservation] = {}
        self._preview_frames: dict[int, tuple[np.ndarray, list[tuple[tuple, str, str]]]] = {}
        self.engines: dict[int, ProctorEngine] = {}
        self.clips: dict[int, ClipRecorder] = {}
        self.live_state: dict[int, dict] = {}
        self.full_recorders: dict = {}  # exam_id -> ExamRecorder (full camera recording)
        self._start_lock = threading.Lock()

    def start(self, exam_id: int, annotated_video: bool = False, checkin: bool = True) -> None:
        with self._start_lock:
            self._start(exam_id, annotated_video, checkin)

    def _start(self, exam_id: int, annotated_video: bool, checkin: bool = True) -> None:
        s = get_settings()
        key = ("exam", exam_id)
        db = new_session()
        source = None
        try:
            ex = db.get(ExamSession, exam_id)
            if ex is None:
                raise ExamError("exam session not found")
            if self.registry.running(key):
                raise ExamError("monitoring is already running for this exam")
            if ex.status == ExamStatus.ended:
                raise ExamError("this exam session has ended")
            source_str, label = resolve_source(ex.video_path, ex.classroom.camera, ExamError)
            cam = ex.classroom.camera
            rules = ExamRules.from_dict(json.loads(ex.rules))
            rules.cooldown_s = rules.cooldown_s or s.exam_alert_cooldown_s
            # Rules count samples as if there were 1 per second; at 2 per second they need twice as many.
            f = round(1 / s.exam_sample_interval_s) if 0.4 <= s.exam_sample_interval_s < 0.9 else 1
            for name in ("phone_min_samples", "phone_window", "extra_person_min_samples", "zone_min_samples",
                         "interaction_min_samples"):
                setattr(rules, name, getattr(rules, name) * f)
            factory = self.observer_factory
            if rules.phone_enabled and rules.phone_detail and self.detail_observer_factory is not None:
                factory = self.detail_observer_factory
            gallery, names = self._roster(db, ex, s)
            try:
                try:
                    observer = factory(embed=gallery is not None)
                except TypeError:  # an observer factory without the embed option (tests)
                    observer = factory()
            except Exception as exc:
                log.exception("Exam vision initialization failed for exam %s", exam_id)
                raise ExamModelError("Exam monitoring could not load its vision models. Check the server log and model files.") from exc
            try:
                source = self.source_factory(source_str, s.exam_sample_interval_s)
            except (OSError, RuntimeError, cv2.error) as exc:
                label = "selected recording" if ex.video_path else "assigned camera"
                raise ExamError(f"Could not open the {label} for this exam.") from exc
            ex.status = ExamStatus.monitoring
            ex.monitoring_started_at = ex.monitoring_started_at or utcnow()
            ex.last_error = None
            if annotated_video:
                ex.annotated_video_path = str(s.private_dir / "annotated" / f"exam_{ex.id}.mp4")
            audit(db, "exam.monitor_start", "exam_session", ex.id, rules=rules.as_dict(), source=label,
                  annotated_video=annotated_video)
            db.commit()
            camera_id = cam.id if (cam is not None and not ex.video_path) else None
            keep, duration, cam_source = ex.keep_evidence, ex.duration_minutes, source_str
            video_out = ex.annotated_video_path if annotated_video else None
            clock = ex.recording_started_at if ex.video_path else None
            room_id = ex.classroom_id
            already_begun = ex.exam_begun_s is not None
            record = bool(s.exam_record_video and ex.record_video and not ex.video_path)
        except Exception:
            if source is not None:
                source.close()
            raise
        finally:
            db.close()
        writer = AnnotatedVideoWriter(Path(video_out), 1 / s.exam_sample_interval_s, title="Exam monitoring",
                                      clock_start=clock) if video_out else None

        field_names = ProctorPolicy.__dataclass_fields__
        policy = ProctorPolicy(**{k: v for k, v in (rules.policy or {}).items() if k in field_names})
        book = IdentityBook(gallery, names, accept=s.exam_identity_accept, margin=s.exam_identity_margin,
                            min_faces=s.exam_identity_min_faces, min_px=s.exam_identity_min_px)
        engine = ProctorEngine(rules, policy, book)
        from app.proctor import zones as mentor_zones
        engine.ignore_zones = mentor_zones.get(room_id)
        # Check-in first when there is a student list: nobody is flagged until the mentor starts the exam.
        engine.phase = "checkin" if (checkin and names and not already_begun) else "exam"
        if engine.phase == "exam" and not already_begun:
            self._mark_begun(exam_id, 0.0)
        self.engines[exam_id] = engine
        open_alerts: dict[str, int] = {}  # open_key -> alert id, to write the final duration of a look
        clip_dir = evidence_dir() / f"exam_{exam_id}" / "clips"

        def clip_done(alert_id, mp4, gif):
            d = new_session()
            try:
                a = d.get(ExamAlert, alert_id)
                if a is not None:
                    a.clip_path, a.gif_path = mp4, gif
                    d.commit()
                    bus.publish(exam_id, "alert_update", {"id": alert_id, "has_clip": bool(mp4), "has_gif": bool(gif)})
            finally:
                d.close()

        recorder = ClipRecorder(s.exam_clip_pre_s, s.exam_clip_post_s, min(8.0, 1 / s.exam_sample_interval_s * 2),
                                clip_dir, s.exam_clip_max_width, clip_done) if keep else None
        if recorder is not None:
            self.clips[exam_id] = recorder
        previous_generation = None
        step_n = 0
        last_people_t = 0.0  # last time a student (not the mentor) was in view
        bus.publish(exam_id, "status", {"status": "monitoring", "running": True})

        def step(frame, t):
            nonlocal previous_generation, step_n, last_people_t
            generation = getattr(source, "generation", None)
            if previous_generation is not None and generation != previous_generation:
                engine.reset_observations()
            previous_generation = generation
            obs, staff = engine.split_staff(observer.observe(frame, t))
            self.latest[exam_id] = obs
            if obs.persons:
                last_people_t = t
            cands, closed = engine.update(obs, frame)
            step_n += 1
            rows = engine.snapshot(obs)
            by_track = {r["track_id"]: r for r in rows if r["track_id"] is not None}
            items = []
            for p in obs.persons:
                r = by_track.get(p.track_id, {})
                lvl = r.get("level", "ok")
                now = r.get("now") or []
                hot = [f for f in now if f in ("red flag", "phone", "standing")]
                aside = [f for f in now if f.startswith("looking") or f in ("hands hidden", "hand hidden", "leaning", "talking")]
                # colour = what is happening RIGHT NOW first, then the score so far
                color = "red" if (hot or lvl == "review") else "amber" if (aside or lvl == "watch") else "green"
                what = (hot or aside)[:1]
                items.append((p.box, short_label(r.get("label"), p.track_id) + (f" · {what[0]}" if what else ""), color))
            items += [(ph.box, "phone", "red") for ph in obs.phones]
            items += [(p.box, "Mentor", "grey") for p in staff]
            self._preview_frames[exam_id] = (frame, items)
            overlay.set_overlay(cam_source, "exam", items)
            alerts = ", ".join(ALERT_LABELS.get(c.type, c.type) for c in cands)
            drawn = None
            if writer is not None or recorder is not None:
                drawn = overlay.draw_items(frame, items)
                _stamp(drawn, t, clock, len(obs.persons), alerts)
            if writer is not None:
                writer.write(frame, t, items, f"people {len(obs.persons)}" + (f"  ALERT: {alerts}" if alerts else ""))
            if recorder is not None and drawn is not None:
                recorder.push(t, drawn)
            new_alerts = []
            db2 = new_session()
            try:
                ex2 = db2.get(ExamSession, exam_id)
                ex2.samples += 1
                for key, dur in closed:
                    aid = open_alerts.pop(key, None)
                    a0 = db2.get(ExamAlert, aid) if aid else None
                    if a0 is not None:
                        a0.duration_s = dur
                        bus.publish(exam_id, "alert_update", {"id": aid, "duration_s": dur})
                for c in cands:
                    ident = engine.book.identity(c.track_id) if c.track_id is not None else None
                    a = ExamAlert(exam_id=exam_id, camera_id=camera_id, type=c.type, video_time_s=round(c.t, 1),
                                  confidence=c.confidence, description=c.description,
                                  evidence_path=save_evidence(frame, c, exam_id) if keep and c.boxes else None,
                                  student_id=ident.student_id if ident else None, track_id=c.track_id,
                                  person_label=ident.label() if ident else None, category=c.category,
                                  severity=c.severity, weight=c.weight, duration_s=c.duration_s)
                    db2.add(a)
                    db2.flush()
                    engine.register(a.id, c)
                    if c.open_key:
                        open_alerts[c.open_key] = a.id
                    if recorder is not None:
                        recorder.request(a.id, c.t, f"alert_{a.id}")
                    emit_event(db2, "exam", "exam.alert", f"exam:alert:{a.id}",
                               {"exam_id": exam_id, "alert_id": a.id, "type": c.type, "t": c.t})
                    new_alerts.append(a)
                db2.commit()
                payloads = [alert_payload(a) for a in new_alerts]
            finally:
                db2.close()
            for pl in payloads:
                bus.publish(exam_id, "alert", pl)
            if step_n % max(1, int(round(1 / s.exam_sample_interval_s))) == 0:  # ~1 update per second
                state = {"t": round(t, 1), "people": len(obs.persons), "samples": step_n, "students": rows,
                         "expected": rules.expected_people, "tracks_total": obs.tracks_created_total,
                         "checkin": engine.checkin(obs), "exam_type": policy.exam_type,
                         "phase": engine.phase, "begun_s": engine.begun_t, "staff": len(staff),
                         "zones": engine.ignore_zones, "frame": [int(frame.shape[1]), int(frame.shape[0])],
                         "staff_boxes": [{"track_id": q.track_id, "box": [round(v) for v in q.box]} for q in staff]}
                # so the mentor never forgets a running exam: time left before it ends by itself, and how
                # long nobody has been in view (the students have left, the exam is probably over)
                lp = self.registry._loops.get(("exam", exam_id))
                if lp is not None and getattr(lp, "started", None) is not None:
                    state["ends_in_s"] = round(lp.started + lp.max_s - time.monotonic())
                state["empty_s"] = round(t - last_people_t, 1)
                self.live_state[exam_id] = state
                bus.publish(exam_id, "state", state)

        def finish(error, stopped):
            full = self.full_recorders.pop(exam_id, None)
            if full is not None:
                full.stop()
            self._preview_frames.pop(exam_id, None)
            if writer is not None:
                writer.close()
            if recorder is not None:
                recorder.flush()
            db2 = new_session()
            try:
                save_participants(db2, exam_id, engine)
                ex2 = db2.get(ExamSession, exam_id)
                ex2.last_error = error
                if ex2.status == ExamStatus.monitoring:
                    # Nothing analysed yet (camera down, stopped at once): allow a restart.
                    ex2.status = ExamStatus.ended if ex2.samples or (not stopped and not error) else ExamStatus.scheduled
                    ex2.monitoring_ended_at = utcnow()
                audit(db2, "exam.monitor_end", "exam_session", exam_id, error=error, stopped_by_user=stopped)
                db2.commit()
            finally:
                db2.close()
            self.latest.pop(exam_id, None)
            self.clips.pop(exam_id, None)
            self.live_state.pop(exam_id, None)
            self.engines.pop(exam_id, None)
            overlay.clear(cam_source, "exam")
            bus.publish(exam_id, "status", {"status": "ended", "running": False, "error": error})

        loop = FrameLoop(f"exam-{exam_id}", source, s.exam_sample_interval_s, duration * 60, step, finish)
        self.registry.start(key, loop)
        if record:  # the whole exam, camera stream as it is (app/proctor/recording.py)
            from app.proctor.recording import ExamRecorder, purge_old_recordings
            purge_old_recordings(s.exam_recording_keep_days)
            self.full_recorders[exam_id] = ExamRecorder(exam_id, cam_source,
                                                        min_free_gb=s.exam_recording_min_free_gb).start()

    @staticmethod
    def _roster(db, ex, s):
        """Reference faces of the students of the exam's course (None when there is no course/photos)."""
        if ex.course_id is None or not s.exam_identity_embed:
            return None, {}
        from app.attendance.service import enrolled_students, load_gallery
        from app.vision.engine import get_face_engine

        try:
            model = get_face_engine().model_name
        except Exception:
            log.warning("face engine unavailable: students will not be named")
            return None, {}
        gallery = load_gallery(db, ex.course_id, model)
        names = {st.id: st.full_name for st in enrolled_students(db, ex.course_id)}
        return (gallery if len(gallery) else None), names

    @staticmethod
    def _mark_begun(exam_id: int, t: float) -> None:
        d = new_session()
        try:
            ex = d.get(ExamSession, exam_id)
            ex.exam_begun_s = round(t, 1)
            audit(d, "exam.begin", "exam_session", exam_id, at_s=round(t, 1))
            d.commit()
        finally:
            d.close()

    def _engine(self, exam_id: int) -> ProctorEngine:
        eng = self.engines.get(exam_id)
        if eng is None or not self.running(exam_id):
            raise ExamError("Monitoring is not running for this exam.")
        return eng

    def begin(self, exam_id: int) -> float:
        """End check-in: from now on events are raised."""
        eng = self._engine(exam_id)
        if eng.phase == "exam":
            raise ExamError("The exam has already started.")
        eng.begin()
        self._mark_begun(exam_id, eng.now)
        bus.publish(exam_id, "status", {"status": "monitoring", "running": True, "phase": "exam"})
        return eng.now

    def verify(self, exam_id: int, student_id: int) -> None:
        self._engine(exam_id).verify(student_id, "mentor")

    def mark_staff(self, exam_id: int, track_id: int) -> None:
        self._engine(exam_id).mark_staff(track_id)

    def unmark_staff(self, exam_id: int, track_id: int) -> None:
        self._engine(exam_id).unmark_staff(track_id)

    def set_zones(self, room_id: int, zones) -> None:
        """A new mentor area applies at once to exams running in that room."""
        db = new_session()
        try:
            ids = [e.id for e in db.scalars(select(ExamSession).where(ExamSession.classroom_id == room_id))]
        finally:
            db.close()
        for i in ids:
            if i in self.engines and self.running(i):
                self.engines[i].ignore_zones = [tuple(z) for z in zones]

    def on_review(self, exam_id: int, alert_id: int, decision: AlertStatus) -> None:
        eng = self.engines.get(exam_id)
        if eng is None:
            return
        if decision in (AlertStatus.false_positive, AlertStatus.dismissed):
            eng.dismiss(alert_id)
        else:
            eng.restore(alert_id)

    def set_identity(self, exam_id: int, track_id: int, student_id: int | None, name: str | None) -> None:
        eng = self.engines.get(exam_id)
        if eng is None or not self.running(exam_id):
            raise ExamError("Monitoring is not running for this exam.")
        if student_id is not None:
            eng.book.names.setdefault(student_id, name or f"Student {student_id}")
        eng.book.set_manual(track_id, student_id)

    def save_track_face(self, exam_id: int, track_id: int, student_id: int, db: Session) -> bool:
        """Keep the track's average camera face as an extra reference for the student."""
        from app.models import FaceEmbedding
        from app.vision.engine import get_face_engine

        eng = self.engines.get(exam_id)
        if eng is None:
            return False
        emb = eng.book.mean_embedding(track_id)
        if emb is None:
            return False
        crop = eng.book.face_crop(track_id)
        path = None
        if crop is not None:
            d = get_settings().private_dir / "enrollment" / str(student_id)
            d.mkdir(parents=True, exist_ok=True)
            path = str(d / f"camera_{uuid.uuid4().hex}.jpg")
            cv2.imwrite(path, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        e = np.asarray(emb, dtype=np.float32)
        db.add(FaceEmbedding(student_id=student_id, vector=e.tobytes(), dim=int(e.shape[0]),
                             model_name=get_face_engine().model_name, det_score=0.9, image_path=path,
                             origin="camera_confirmed", face_px=None, quality_note="confirmed by mentor during an exam"))
        if eng.book.gallery is not None:  # use it at once for this exam too
            from app.vision.matcher import Gallery
            g = eng.book.gallery
            emb_map: dict[int, list] = {}
            for owner, row in zip(g._owners.tolist(), g._matrix):
                emb_map.setdefault(owner, []).append(row)
            emb_map.setdefault(student_id, []).append(e)
            eng.book.gallery = Gallery(emb_map)
        return True

    def stop(self, exam_id: int) -> bool:
        return self.registry.stop(("exam", exam_id))

    def extend(self, exam_id: int, minutes: int) -> int:
        """Give a running exam more time; returns the new planned length in minutes."""
        lp = self.registry._loops.get(("exam", exam_id))
        if lp is None or not self.running(exam_id):
            raise ExamError("Monitoring is not running for this exam.")
        lp.max_s += minutes * 60
        db = new_session()
        try:
            ex = db.get(ExamSession, exam_id)
            ex.duration_minutes = int(round(lp.max_s / 60))
            audit(db, "exam.extend", "exam_session", exam_id, minutes=minutes)
            db.commit()
            return ex.duration_minutes
        finally:
            db.close()

    def running(self, exam_id: int) -> bool:
        return self.registry.running(("exam", exam_id))

    def preview(self, exam_id: int) -> np.ndarray:
        if not self.running(exam_id):
            raise ExamError("Monitoring is not running for this exam.")
        if error := self.registry.source_error(("exam", exam_id)):
            raise ExamError(error)
        snapshot = self._preview_frames.get(exam_id)
        if snapshot is None:
            raise ExamError("Waiting for the first exam frame to be analysed…")
        return overlay.draw_items(*snapshot)


def review_alert(db: Session, alert: ExamAlert, decision: AlertStatus, reviewer: str, comment: str | None) -> None:
    if decision == AlertStatus.pending:
        raise ExamError("choose a decision other than 'pending'")
    old = alert.status.value
    alert.status = decision
    alert.reviewer = reviewer
    alert.review_comment = comment
    alert.reviewed_at = utcnow()
    audit(db, "exam.alert_review", "exam_alert", alert.id, old=old, new=decision.value, reviewer=reviewer)


def exam_report(db: Session, ex: ExamSession) -> dict:
    alerts = list(db.scalars(select(ExamAlert).where(ExamAlert.exam_id == ex.id).order_by(ExamAlert.video_time_s)))
    by_status = Counter(a.status.value for a in alerts)
    by_type = Counter(a.type for a in alerts)
    return {
        "exam_id": ex.id, "exam_code": ex.exam_code, "status": ex.status.value,
        "monitoring_started_at": ex.monitoring_started_at, "monitoring_ended_at": ex.monitoring_ended_at,
        "samples": ex.samples, "last_error": ex.last_error,
        "source": "video: " + Path(ex.video_path).name if ex.video_path else "camera",
        "has_video": bool(ex.annotated_video_path and Path(ex.annotated_video_path).exists()),
        "alerts_total": len(alerts), "by_status": dict(by_status), "by_type": dict(by_type),
        "unreviewed": by_status.get("pending", 0),
        "by_category": dict(Counter(a.category or "other" for a in alerts)),
        "participants": [{"label": r.label, "student_id": r.student_id, "score": r.score, "level": r.level,
                          "events": r.events, "identity_source": r.identity_source}
                         for r in db.scalars(select(ExamParticipant).where(ExamParticipant.exam_id == ex.id)
                                             .order_by(ExamParticipant.score.desc()))],
        "note": ("Alerts are observations for human review. 'Event confirmed' means the supervisor saw "
                 "the event; it is not a finding that an exam rule was broken."),
    }


def purge_expired_evidence(db: Session) -> int:
    """Delete evidence images whose retention period has passed. Returns files removed."""
    removed = 0
    now = utcnow()
    for ex in db.scalars(select(ExamSession).where(ExamSession.status == ExamStatus.ended)):
        end = ex.monitoring_ended_at
        if end is None:
            continue
        if end.tzinfo is None:  # SQLite returns naive datetimes
            end = end.replace(tzinfo=now.tzinfo)
        if now - end < timedelta(days=ex.evidence_retention_days):
            continue
        for a in db.scalars(select(ExamAlert).where(ExamAlert.exam_id == ex.id, ExamAlert.evidence_path.is_not(None))):
            Path(a.evidence_path).unlink(missing_ok=True)
            a.evidence_path = None
            removed += 1
    if removed:
        audit(db, "exam.evidence_purged", "exam_alert", None, files=removed)
    return removed
