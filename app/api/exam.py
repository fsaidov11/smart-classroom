"""Exam invigilation (supervisor)."""
import asyncio
import csv
import io
import json
import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.exam.rules import ExamRules
from app.agents.exam.service import (ALERT_LABELS, ExamAgent, ExamError, ExamModelError, alert_payload, exam_report,
                                     review_alert)
from app.proctor.bus import bus
from app.proctor.policy import CRITERIA, NOT_FLAGGED, EVENT_TYPES, ProctorPolicy
from app.api.deps import current_role, get_exam
from app.attendance.service import audit
from app.config import get_settings
from app.db import get_db
from app.schemas import to_utc
from app.models import AlertStatus, Classroom, Course, ExamAlert, ExamParticipant, ExamSession, ExamStatus, Student
from app.vision.overlay import encode_preview

router = APIRouter()


class ZoneIn(BaseModel):
    name: str
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)


class RulesIn(BaseModel):
    """Which events to look for, and how long they must persist (in samples, ~1 per second)."""

    model_config = {"extra": "forbid"}  # a misspelt rule name must fail loudly, not be ignored

    phone_enabled: bool = True
    phone_detail: bool = False
    phone_min_samples: int = Field(3, ge=1)
    phone_window: int = Field(5, ge=1)
    phone_min_score: float = Field(0.30, ge=0.05, le=0.95)
    extra_person_enabled: bool = True
    expected_people: int | None = Field(None, ge=0, description="students + staff expected in camera view")
    extra_person_tolerance: int = Field(0, ge=0)
    extra_person_min_samples: int = Field(5, ge=1)
    restricted_zones: list[ZoneIn] = []
    zone_min_samples: int = Field(3, ge=1)
    head_turns_enabled: bool = False
    head_turn_yaw: float = Field(45, ge=20, le=90)
    head_turn_count: int = Field(4, ge=2)
    head_turn_window_s: float = Field(60, ge=10)
    interaction_enabled: bool = False
    interaction_distance: float = Field(2.5, gt=0)
    interaction_min_samples: int = Field(5, ge=1)
    cooldown_s: float = Field(60, ge=5)
    policy: dict = Field(default_factory=dict, description="proctoring policy overrides, see app/proctor/policy.py")


class ExamIn(BaseModel):
    exam_code: str = Field(min_length=1, max_length=50)
    classroom_id: int
    course_id: int | None = None
    title: str | None = None
    supervisor_name: str = Field(min_length=1, max_length=200)
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    duration_minutes: int = Field(120, ge=1, le=480)
    rules: RulesIn = RulesIn()
    keep_evidence: bool = True
    evidence_retention_days: int | None = Field(None, ge=1, le=365)
    record_video: bool = Field(True, description="record the whole exam (camera stream as it is) for review and future updates")
    video_path: str | None = Field(None, max_length=500, description="recorded video instead of the live camera")
    recording_started_at: datetime | None = None


    utc_times = field_validator("starts_at", "ends_at", "recording_started_at")(lambda cls, v: to_utc(v))


class MonitorStartIn(BaseModel):
    annotated_video: bool = False
    checkin: bool = Field(True, description="verify every student by face before the exam begins (needs a student list)")


class ReviewIn(BaseModel):
    decision: AlertStatus
    reviewer: str = Field(min_length=1, max_length=200)
    comment: str | None = Field(None, max_length=1000)


def _exam_out(ex: ExamSession, running: bool) -> dict:
    return {
        "id": ex.id, "exam_code": ex.exam_code, "title": ex.title, "course_id": ex.course_id,
        "classroom_id": ex.classroom_id, "supervisor_name": ex.supervisor_name, "status": ex.status.value,
        "running": running, "snapshot_url": f"/exams/{ex.id}/snapshot.jpg",
        "starts_at": ex.starts_at, "ends_at": ex.ends_at,
        "monitoring_started_at": ex.monitoring_started_at, "monitoring_ended_at": ex.monitoring_ended_at,
        "duration_minutes": ex.duration_minutes, "rules": json.loads(ex.rules), "keep_evidence": ex.keep_evidence,
        "evidence_retention_days": ex.evidence_retention_days, "samples": ex.samples, "last_error": ex.last_error,
        "record_video": bool(ex.record_video) and get_settings().exam_record_video and not ex.video_path,
        "recordings": _recordings_summary(ex.id),
        "video_path": ex.video_path, "recording_started_at": ex.recording_started_at,
        "has_video": bool(ex.annotated_video_path and Path(ex.annotated_video_path).exists()),
        "exam_begun_s": ex.exam_begun_s,
    }


def _alert_out(a: ExamAlert) -> dict:
    return {
        "id": a.id, "exam_id": a.exam_id, "camera_id": a.camera_id, "type": a.type,
        "label": ALERT_LABELS.get(a.type, a.type), "video_time_s": a.video_time_s, "occurred_at": a.occurred_at,
        "confidence": a.confidence, "description": a.description,
        "has_evidence": bool(a.evidence_path and Path(a.evidence_path).exists()),
        "student_id": a.student_id, "track_id": a.track_id, "person": a.person_label, "category": a.category,
        "severity": a.severity, "weight": a.weight, "duration_s": a.duration_s,
        "has_clip": bool(a.clip_path and Path(a.clip_path).exists()),
        "has_gif": bool(a.gif_path and Path(a.gif_path).exists()),
        "status": a.status.value, "reviewer": a.reviewer, "review_comment": a.review_comment,
        "reviewed_at": a.reviewed_at,
    }


def _exam(db: Session, exam_id: int) -> ExamSession:
    ex = db.get(ExamSession, exam_id)
    if ex is None:
        raise HTTPException(404, "exam session not found")
    return ex


def _with_criteria(policy: dict) -> dict:
    """Freeze the exam type's criteria into the exam, so later edits do not change past exams."""
    from app.proctor import criteria
    exam_type = policy.get("exam_type") if policy.get("exam_type") in criteria.PRESETS else "paper"
    allowed = {**criteria.load()[exam_type], **(policy.get("allowed") or {})}
    return {**policy, "exam_type": exam_type, "allowed": allowed}


@router.post("/exams", status_code=201)
def create_exam(body: ExamIn, db: Session = Depends(get_db)):
    if db.get(Classroom, body.classroom_id) is None:
        raise HTTPException(404, "classroom not found")
    if body.course_id is not None and db.get(Course, body.course_id) is None:
        raise HTTPException(404, "course not found")
    rules = ExamRules.from_dict(body.rules.model_dump())
    rules.policy = _with_criteria(rules.policy or {})
    allowed = rules.policy["allowed"]
    rules.phone_enabled = rules.phone_enabled and not allowed.get("phone", False)
    rules.interaction_enabled = rules.interaction_enabled or not allowed.get("talking", True)
    rules.extra_person_enabled = rules.extra_person_enabled and not allowed.get("extra_person", False)
    ex = ExamSession(
        exam_code=body.exam_code, classroom_id=body.classroom_id, course_id=body.course_id, title=body.title,
        supervisor_name=body.supervisor_name, starts_at=body.starts_at, ends_at=body.ends_at,
        duration_minutes=body.duration_minutes, rules=json.dumps(rules.as_dict()), keep_evidence=body.keep_evidence,
        evidence_retention_days=body.evidence_retention_days or get_settings().default_evidence_retention_days,
        video_path=body.video_path, recording_started_at=body.recording_started_at)
    if body.video_path and not Path(body.video_path).is_file():
        raise HTTPException(422, f"video file not found on the server: {body.video_path}")
    db.add(ex)
    db.flush()
    audit(db, "exam.create", "exam_session", ex.id, rules=rules.as_dict())
    db.commit()
    return _exam_out(ex, False)


@router.get("/exams")
def list_exams(db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    return [_exam_out(e, agent.running(e.id)) for e in db.scalars(select(ExamSession).order_by(ExamSession.id.desc()))]


@router.get("/exams/{exam_id}")
def get_exam_session(exam_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    return _exam_out(_exam(db, exam_id), agent.running(exam_id))


@router.post("/exams/{exam_id}/monitor/start")
def start(exam_id: int, body: MonitorStartIn | None = None, db: Session = Depends(get_db),
          agent: ExamAgent = Depends(get_exam)):
    _exam(db, exam_id)
    try:
        agent.start(exam_id, annotated_video=bool(body and body.annotated_video), checkin=body.checkin if body else True)
    except ExamModelError as e:
        raise HTTPException(503, str(e)) from None
    except ExamError as e:
        raise HTTPException(409, str(e)) from None
    db.expire_all()
    return _exam_out(_exam(db, exam_id), agent.running(exam_id))


@router.post("/exams/{exam_id}/monitor/stop")
def stop(exam_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    _exam(db, exam_id)
    if not agent.stop(exam_id):
        raise HTTPException(409, "monitoring is not running for this exam")
    db.expire_all()
    return _exam_out(_exam(db, exam_id), agent.running(exam_id))


class ExtendIn(BaseModel):
    minutes: int = Field(15, ge=1, le=240)


@router.post("/exams/{exam_id}/extend")
def extend(exam_id: int, body: ExtendIn | None = None, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    """Add time to a running exam (it ends by itself at its planned length)."""
    _exam(db, exam_id)
    try:
        agent.extend(exam_id, (body or ExtendIn()).minutes)
    except ExamError as e:
        raise HTTPException(409, str(e))
    db.expire_all()
    return _exam_out(_exam(db, exam_id), agent.running(exam_id))


def _recordings_summary(exam_id: int) -> dict:
    from app.proctor.recording import list_recordings
    files = list_recordings(exam_id)
    return {"files": len(files), "size_mb": round(sum(f["size_mb"] for f in files), 1)}


@router.get("/exams/{exam_id}/recordings")
def recordings(exam_id: int, db: Session = Depends(get_db)):
    """The exam's full recording: 10-minute pieces, oldest first."""
    from app.proctor.recording import list_recordings
    _exam(db, exam_id)
    return [{**f, "url": f"/api/exams/{exam_id}/recordings/{f['name']}"} for f in list_recordings(exam_id)]


@router.get("/exams/{exam_id}/recordings/{name}")
def recording_file(exam_id: int, name: str, db: Session = Depends(get_db)):
    from app.proctor.recording import exam_dir
    _exam(db, exam_id)
    if "/" in name or "\\" in name or ".." in name or not name.endswith(".mp4"):
        raise HTTPException(404, "not found")
    path = exam_dir(exam_id) / name
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="video/mp4", filename=name)


@router.get("/exams/{exam_id}/snapshot.jpg")
def exam_snapshot(exam_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    _exam(db, exam_id)
    try:
        frame = agent.preview(exam_id)
    except ExamError as e:
        raise HTTPException(409, str(e)) from None
    jpeg = encode_preview(frame)
    if jpeg is None:
        raise HTTPException(502, "Could not encode the exam frame.")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/exams/{exam_id}/video")
def exam_video(exam_id: int, db: Session = Depends(get_db)):
    ex = _exam(db, exam_id)
    if not ex.annotated_video_path or not Path(ex.annotated_video_path).exists():
        raise HTTPException(404, "no annotated video for this exam")
    return FileResponse(ex.annotated_video_path, media_type="video/mp4", headers={"Cache-Control": "no-store"})


@router.get("/exams/{exam_id}/alerts")
def list_alerts(exam_id: int, status: AlertStatus | None = None, after_id: int = 0, db: Session = Depends(get_db)):
    _exam(db, exam_id)
    q = select(ExamAlert).where(ExamAlert.exam_id == exam_id, ExamAlert.id > after_id).order_by(ExamAlert.id)
    if status is not None:
        q = q.where(ExamAlert.status == status)
    return [_alert_out(a) for a in db.scalars(q)]


@router.get("/alerts/{alert_id}/evidence")
def evidence(alert_id: int, db: Session = Depends(get_db), role: str = Depends(current_role)):
    a = db.get(ExamAlert, alert_id)
    if a is None or not a.evidence_path or not Path(a.evidence_path).exists():
        raise HTTPException(404, "no evidence image for this alert")
    audit(db, "exam.evidence_viewed", "exam_alert", alert_id, role=role)
    db.commit()
    return FileResponse(a.evidence_path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/alerts/{alert_id}/review")
def review(alert_id: int, body: ReviewIn, request: Request, db: Session = Depends(get_db),
           agent: ExamAgent = Depends(get_exam)):
    a = db.get(ExamAlert, alert_id)
    if a is None:
        raise HTTPException(404, "alert not found")
    m = getattr(request.state, "member", None)  # a personal key: the review carries the real person's name
    reviewer = m["name"] if m else body.reviewer
    try:
        review_alert(db, a, body.decision, reviewer, body.comment)
    except ExamError as e:
        raise HTTPException(422, str(e))
    db.commit()
    agent.on_review(a.exam_id, a.id, body.decision)
    out = _alert_out(a)
    bus.publish(a.exam_id, "alert_update", {"id": a.id, "status": a.status.value, "reviewer": a.reviewer,
                                            "review_comment": a.review_comment})
    return out


@router.get("/exams/{exam_id}/report")
def report(exam_id: int, db: Session = Depends(get_db)):
    return exam_report(db, _exam(db, exam_id))


@router.get("/exams/{exam_id}/report.pdf")
def report_pdf(exam_id: int, lang: str | None = None, db: Session = Depends(get_db)):
    """A one-page formal PDF for the administration (lang: en, ru or tg; default: the main report language)."""
    from app.reports.pdf import exam_report_html, lang_or_default, pdf_response
    _exam(db, exam_id)
    lg = lang_or_default(db, lang)
    return pdf_response(exam_report_html(db, exam_id, lg), f"exam_report_{exam_id}_{lg}")


@router.get("/exams/{exam_id}/report.csv")
def report_csv(exam_id: int, db: Session = Depends(get_db)):
    ex = _exam(db, exam_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["alert_id", "time_s", "type", "confidence", "description", "status", "reviewer", "comment"])
    for a in db.scalars(select(ExamAlert).where(ExamAlert.exam_id == exam_id).order_by(ExamAlert.video_time_s)):
        w.writerow([a.id, a.video_time_s, ALERT_LABELS.get(a.type, a.type), a.confidence, a.description,
                    a.status.value, a.reviewer or "", a.review_comment or ""])
    name = f"exam_{ex.exam_code}_alerts.csv"
    return StreamingResponse(iter(["﻿" + buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ----------------------------------------------------------------------------- proctoring (v0.4)
class IdentityIn(BaseModel):
    student_id: int | None = None  # None clears a manual assignment
    save_face: bool = True  # keep this camera face as an extra reference photo (better recognition next time)


class CriteriaIn(BaseModel):
    exam_type: str
    allowed: dict[str, bool]


def _file(path: str | None, media: str, what: str) -> FileResponse:
    if not path or not Path(path).exists():
        raise HTTPException(404, f"no {what}")
    return FileResponse(path, media_type=media, headers={"Cache-Control": "no-store"})


@router.get("/proctor/policy")
def policy():
    """The criteria in plain words, the defaults, and what is never flagged. Shown in the UI."""
    return {"criteria": CRITERIA, "not_flagged": NOT_FLAGGED, "defaults": ProctorPolicy().as_dict(),
            "event_types": {k: {"category": v[0], "severity": v[1], "weight": v[2], "label": v[3]}
                            for k, v in EVENT_TYPES.items()}}


@router.get("/alerts/{alert_id}/clip.mp4")
def alert_clip(alert_id: int, db: Session = Depends(get_db), role: str = Depends(current_role)):
    a = db.get(ExamAlert, alert_id)
    if a is None:
        raise HTTPException(404, "alert not found")
    audit(db, "exam.clip_viewed", "exam_alert", alert_id, role=role)
    db.commit()
    return _file(a.clip_path, "video/mp4", "clip for this alert (it may still be recording)")


@router.get("/alerts/{alert_id}/clip.gif")
def alert_gif(alert_id: int, db: Session = Depends(get_db)):
    a = db.get(ExamAlert, alert_id)
    if a is None:
        raise HTTPException(404, "alert not found")
    return _file(a.gif_path, "image/gif", "gif for this alert (it may still be recording)")


@router.get("/exams/{exam_id}/state")
def live_state(exam_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    _exam(db, exam_id)
    return agent.live_state.get(exam_id) or {"t": 0, "people": 0, "students": [], "samples": 0}


@router.get("/exams/{exam_id}/participants")
def participants(exam_id: int, db: Session = Depends(get_db)):
    _exam(db, exam_id)
    rows = db.scalars(select(ExamParticipant).where(ExamParticipant.exam_id == exam_id).order_by(ExamParticipant.score.desc()))
    return [{"id": r.id, "label": r.label, "student_id": r.student_id, "identity_source": r.identity_source,
             "identity_score": r.identity_score, "score": r.score, "level": r.level, "events": r.events,
             "first_seen_s": r.first_seen_s, "last_seen_s": r.last_seen_s,
             "has_face": bool(r.face_path and Path(r.face_path).exists())} for r in rows]


@router.get("/participants/{pid}/face.jpg")
def participant_face(pid: int, db: Session = Depends(get_db)):
    r = db.get(ExamParticipant, pid)
    if r is None:
        raise HTTPException(404, "participant not found")
    return _file(r.face_path, "image/jpeg", "face image")


@router.post("/exams/{exam_id}/tracks/{track_id}/identity")
def set_identity(exam_id: int, track_id: int, body: IdentityIn, db: Session = Depends(get_db),
                 agent: ExamAgent = Depends(get_exam)):
    _exam(db, exam_id)
    name = None
    if body.student_id is not None:
        st = db.get(Student, body.student_id)
        if st is None:
            raise HTTPException(404, "student not found")
        name = st.full_name
    try:
        agent.set_identity(exam_id, track_id, body.student_id, name)
    except ExamError as e:
        raise HTTPException(409, str(e)) from None
    saved = False
    if body.student_id is not None and body.save_face:
        saved = agent.save_track_face(exam_id, track_id, body.student_id, db)
    audit(db, "exam.identity_set", "exam_session", exam_id, track=track_id, student=body.student_id, face_saved=saved)
    db.commit()
    return {"ok": True, "face_saved": saved}


@router.get("/proctor/criteria")
def get_criteria():
    from app.proctor import criteria
    return {"presets": criteria.PRESETS, "catalog": criteria.CATALOG, "values": criteria.load(),
            "always_allowed": criteria.ALWAYS_ALLOWED, "not_detected": criteria.NOT_DETECTED}


@router.put("/proctor/criteria")
def put_criteria(body: CriteriaIn, db: Session = Depends(get_db), role: str = Depends(current_role)):
    from app.proctor import criteria
    if role != "admin":
        raise HTTPException(403, "only an administrator can change the criteria")
    try:
        values = criteria.save(body.exam_type, body.allowed)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    audit(db, "proctor.criteria", "criteria", None, exam_type=body.exam_type, allowed=body.allowed)
    db.commit()
    return {"values": values}


@router.get("/exams/{exam_id}/roster")
def roster(exam_id: int, db: Session = Depends(get_db)):
    ex = _exam(db, exam_id)
    if ex.course_id is None:
        return []
    from app.attendance.service import enrolled_students
    return [{"id": s.id, "name": s.full_name, "number": s.student_number, "photos": len(s.faces)}
            for s in enrolled_students(db, ex.course_id)]


def _sse(msg: dict) -> str:
    return f"event: {msg['kind']}\ndata: {json.dumps({'exam_id': msg['exam_id'], **{'data': msg['data']}}, default=str)}\n\n"


async def _event_stream(request: Request, exam_id: int | None, first: list[dict]):
    q = bus.subscribe(exam_id)
    try:
        # proxies such as a Cloudflare Tunnel hold back small pieces of a stream: 2 KB of padding first and
        # a ping every 5 s make them pass the updates through at once
        yield ":" + " " * 2048 + "\n\n"
        yield 'event: hello\ndata: {"exam_id": null, "data": {}}\n\n'  # the page knows the stream works
        for m in first:
            yield _sse(m)
        while not await request.is_disconnected():
            try:
                yield _sse(await asyncio.wait_for(q.get(), timeout=5))
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
    finally:
        bus.unsubscribe(q)


@router.get("/exams/{exam_id}/stream")
async def exam_stream(exam_id: int, request: Request, db: Session = Depends(get_db),
                      agent: ExamAgent = Depends(get_exam)):
    """Server-sent events for one exam: alert, alert_update, state, status."""
    _exam(db, exam_id)
    first = []
    if exam_id in agent.live_state:
        first.append({"kind": "state", "exam_id": exam_id, "data": agent.live_state[exam_id]})
    return StreamingResponse(_event_stream(request, exam_id, first), media_type="text/event-stream",
                             headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/live/stream")
async def all_stream(request: Request):
    """Every exam at once (administrator overview)."""
    return StreamingResponse(_event_stream(request, None, []), media_type="text/event-stream",
                             headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/exams/{exam_id}/live.mjpg")
async def live_mjpeg(exam_id: int, request: Request, db: Session = Depends(get_db),
                     agent: ExamAgent = Depends(get_exam)):
    """The annotated live picture (names, scores, boxes) as a motion-JPEG stream."""
    _exam(db, exam_id)

    async def gen():
        last = None
        while not await request.is_disconnected():
            snap = agent._preview_frames.get(exam_id)
            if snap is not None and snap is not last:
                last = snap
                from app.vision.overlay import draw_items
                jpeg = await asyncio.to_thread(lambda: encode_preview(draw_items(*snap)))
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------- students for face recognition
class NewStudentIn(BaseModel):
    full_name: str = Field(min_length=1, max_length=200)
    student_number: str = Field(min_length=1, max_length=64)


@router.get("/proctor/courses/{course_id}/roster")
def course_roster(course_id: int, db: Session = Depends(get_db)):
    from app.attendance.service import enrolled_students
    if db.get(Course, course_id) is None:
        raise HTTPException(404, "course not found")
    return [{"id": s.id, "name": s.full_name, "number": s.student_number,
             "faces": [{"id": f.id, "origin": f.origin, "has_image": bool(f.image_path and Path(f.image_path).exists())}
                       for f in s.faces]}
            for s in enrolled_students(db, course_id)]


@router.post("/proctor/courses/{course_id}/students", status_code=201)
def add_student(course_id: int, body: NewStudentIn, db: Session = Depends(get_db), role: str = Depends(current_role)):
    from app.models import Enrollment
    if role != "admin":
        raise HTTPException(403, "only an administrator can add students")
    if db.get(Course, course_id) is None:
        raise HTTPException(404, "course not found")
    st = db.scalar(select(Student).where(Student.student_number == body.student_number))
    if st is None:
        st = Student(full_name=body.full_name, student_number=body.student_number)
        db.add(st)
        db.flush()
    if db.scalar(select(Enrollment).where(Enrollment.course_id == course_id, Enrollment.student_id == st.id)) is None:
        db.add(Enrollment(course_id=course_id, student_id=st.id))
    audit(db, "proctor.student_add", "student", st.id, course=course_id)
    db.commit()
    return {"id": st.id, "name": st.full_name, "number": st.student_number, "faces": []}


@router.get("/proctor/faces/{face_id}.jpg")
def face_image(face_id: int, db: Session = Depends(get_db)):
    from app.models import FaceEmbedding
    f = db.get(FaceEmbedding, face_id)
    if f is None:
        raise HTTPException(404, "face not found")
    return _file(f.image_path, "image/jpeg", "image for this face")


# ----------------------------------------------------------------------------- rooms (classrooms with cameras)
_STILLS: dict[int, tuple[float, bytes]] = {}
_COUNTS: dict[int, int] = {}
_COUNTER = None
_STILL_LOCKS: dict[int, "asyncio.Lock"] = {}
STILL_MAX_AGE_S = 55.0


@router.get("/proctor/rooms")
def rooms(request: Request, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    from app.models import Camera
    from app.api.quick import running_class
    act = getattr(request.app.state, "activity", None)
    running = {}
    for ex in db.scalars(select(ExamSession).where(ExamSession.status == ExamStatus.monitoring)):
        if agent.running(ex.id) and not ex.video_path:
            running[ex.classroom_id] = {"id": ex.id, "code": ex.exam_code}
    out = []
    for r in db.scalars(select(Classroom).where(Classroom.active).order_by(Classroom.name)):
        cam = db.get(Camera, r.camera_id) if r.camera_id else None
        out.append({"id": r.id, "name": r.name, "code": r.code, "building": r.building,
                    "camera": {"id": cam.id, "name": cam.name, "active": cam.active,
                               "kind": "dss" if cam.source.startswith("dss://") else "rtsp" if cam.source.startswith("rtsp") else "file"}
                    if cam else None,
                    "exam": running.get(r.id), "lesson": running_class(db, act, r.id) if act and not running.get(r.id) else None,
                    "people": _COUNTS.get(r.id)})
    return out


def _count_people(frame) -> int | None:
    """People visible in a room picture (person detector only, nobody is identified)."""
    global _COUNTER
    try:
        if _COUNTER is None:
            from app.config import get_settings
            from app.vision.detector import YoloxDetector, build_detector, ensure_model
            s = get_settings()
            _COUNTER = YoloxDetector(ensure_model(s.model_dir, s.yolox_model))  # one plain pass, no tiles: cheap
        import cv2
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (1280, int(h * 1280 / w))) if w > 1280 else frame
        return sum(1 for d in _COUNTER.detect(small) if d.label == "person" and d.score >= 0.35)
    except Exception:
        return None


def _grab_still(source: str, timeout_s: float = 12.0, room_id: int | None = None) -> bytes | None:
    from app.vision.sources import get_hub
    src = get_hub().open(source, 0.5, consumer="preview")
    try:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            frame = src.next_frame()
            if frame is not None:
                if room_id is not None:
                    n = _count_people(frame)
                    if n is not None:
                        _COUNTS[room_id] = n
                return encode_preview(frame)
            if src.exhausted:
                return None
            time.sleep(0.2)
        return None
    finally:
        src.close()


@router.get("/proctor/rooms/{room_id}/still.jpg")
async def room_still(room_id: int, db: Session = Depends(get_db)):
    """One recent picture from the room's camera (cached for 20 s, so pages do not hammer the cameras)."""
    from app.models import Camera
    r = db.get(Classroom, room_id)
    if r is None or not r.camera_id:
        raise HTTPException(404, "this room has no camera")
    cam = db.get(Camera, r.camera_id)
    cached = _STILLS.get(room_id)
    if cached and time.monotonic() - cached[0] < STILL_MAX_AGE_S:
        return Response(cached[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    lock = _STILL_LOCKS.setdefault(room_id, asyncio.Lock())
    async with lock:
        cached = _STILLS.get(room_id)
        if not (cached and time.monotonic() - cached[0] < STILL_MAX_AGE_S):
            try:
                jpeg = await asyncio.to_thread(_grab_still, cam.source, 12.0, room_id)
            except Exception:
                jpeg = None
            if jpeg is None:
                raise HTTPException(503, "the camera did not send a picture")
            _STILLS[room_id] = (time.monotonic(), jpeg)
    return Response(_STILLS[room_id][1], media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-People": str(_COUNTS.get(room_id, ""))})


@router.get("/proctor/rooms/{room_id}/people")
def room_people(room_id: int):
    return {"people": _COUNTS.get(room_id)}


@router.get("/proctor/students/{student_id}/photo.jpg")
def student_photo(student_id: int, db: Session = Depends(get_db)):
    st = db.get(Student, student_id)
    if st is None:
        raise HTTPException(404, "student not found")
    face = next((f for f in sorted(st.faces, key=lambda f: f.origin != "photo") if f.image_path and Path(f.image_path).exists()), None)
    if face is None:
        raise HTTPException(404, "no photo")
    return FileResponse(face.image_path, media_type="image/jpeg", headers={"Cache-Control": "max-age=300"})



# ----------------------------------------------------------------------------- check-in and the mentor
class ZonesIn(BaseModel):
    zones: list[list[float]] = Field(default_factory=list, description="[x1, y1, x2, y2] as fractions of the picture")


@router.post("/exams/{exam_id}/begin")
def begin_exam(exam_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    """Close check-in and start raising events."""
    _exam(db, exam_id)
    try:
        t = agent.begin(exam_id)
    except ExamError as e:
        raise HTTPException(409, str(e)) from None
    db.expire_all()
    return {**_exam_out(_exam(db, exam_id), agent.running(exam_id)), "begun_s": t}


@router.post("/exams/{exam_id}/checkin/{student_id}")
def verify_student(exam_id: int, student_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    """The mentor checked this student by hand (for example, the face did not match the photo)."""
    _exam(db, exam_id)
    if db.get(Student, student_id) is None:
        raise HTTPException(404, "student not found")
    try:
        agent.verify(exam_id, student_id)
    except ExamError as e:
        raise HTTPException(409, str(e)) from None
    audit(db, "exam.checkin_manual", "exam_session", exam_id, student=student_id)
    db.commit()
    return {"ok": True}


@router.post("/exams/{exam_id}/tracks/{track_id}/staff")
def mark_mentor(exam_id: int, track_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    """This person is the mentor: stop tracking them and drop their events."""
    _exam(db, exam_id)
    if agent.running(exam_id):  # live: stop tracking them; after the exam: only their events are dropped
        try:
            agent.mark_staff(exam_id, track_id)
        except ExamError as e:
            raise HTTPException(409, str(e)) from None
    n = 0
    for a in db.scalars(select(ExamAlert).where(ExamAlert.exam_id == exam_id, ExamAlert.track_id == track_id,
                                                ExamAlert.status == AlertStatus.pending)):
        a.status, a.reviewer, a.review_comment, a.reviewed_at = AlertStatus.dismissed, "system", "This person is the mentor", a.occurred_at
        n += 1
        bus.publish(exam_id, "alert_update", {"id": a.id, "status": "dismissed", "reviewer": "system", "review_comment": "This person is the mentor"})
    audit(db, "exam.mark_mentor", "exam_session", exam_id, track=track_id, alerts_dismissed=n)
    db.commit()
    return {"ok": True, "alerts_dismissed": n}


@router.delete("/exams/{exam_id}/tracks/{track_id}/staff")
def unmark_mentor(exam_id: int, track_id: int, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    """Not the mentor: track this person as a student again (also inside the mentor area)."""
    _exam(db, exam_id)
    if not agent.running(exam_id):
        raise HTTPException(409, "the exam is not running")
    try:
        agent.unmark_staff(exam_id, track_id)
    except ExamError as e:
        raise HTTPException(409, str(e)) from None
    audit(db, "exam.unmark_mentor", "exam_session", exam_id, track=track_id)
    db.commit()
    return {"ok": True}


@router.get("/proctor/rooms/{room_id}/mentor-zone")
def get_zone(room_id: int):
    from app.proctor import zones
    return {"zones": zones.get(room_id)}


@router.put("/proctor/rooms/{room_id}/mentor-zone")
def put_zone(room_id: int, body: ZonesIn, db: Session = Depends(get_db), agent: ExamAgent = Depends(get_exam)):
    from app.proctor import zones
    if db.get(Classroom, room_id) is None:
        raise HTTPException(404, "room not found")
    clean = zones.put(room_id, body.zones)
    agent.set_zones(room_id, clean)
    audit(db, "proctor.mentor_zone", "classroom", room_id, zones=clean)
    db.commit()
    return {"zones": clean}
