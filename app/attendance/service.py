"""Attendance business rules. Pure database logic, no camera code, so it is easy to test."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import (
    AttendanceMethod,
    AttendanceRecord,
    AttendanceStatus,
    AuditLog,
    ClassSession,
    Enrollment,
    FaceEmbedding,
    RecognitionReview,
    ReviewStatus,
    Student,
    utcnow,
)
from app.vision.matcher import Gallery, MatchResult


def _emit(db: Session, type_: str, key: str, payload: dict) -> None:
    from app.agents.base import emit_event

    emit_event(db, "attendance", type_, key, payload)


def audit(db: Session, action: str, entity: str, entity_id: int | None, **detail) -> None:
    db.add(AuditLog(action=action, entity=entity, entity_id=entity_id, detail=json.dumps(detail, default=str) if detail else None))


def enrolled_students(db: Session, course_id: int) -> list[Student]:
    stmt = (
        select(Student)
        .join(Enrollment, Enrollment.student_id == Student.id)
        .where(Enrollment.course_id == course_id, Student.active.is_(True))
        .order_by(Student.full_name)
    )
    return list(db.scalars(stmt))


def load_gallery(db: Session, course_id: int, model_name: str) -> Gallery:
    """Reference embeddings of the course's enrolled students, for one model only.

    Embeddings from different models live in different vector spaces and must
    never be compared, so we filter by model_name.
    """
    ids = [s.id for s in enrolled_students(db, course_id)]
    if not ids:
        return Gallery({})
    rows = db.scalars(
        select(FaceEmbedding).where(FaceEmbedding.student_id.in_(ids), FaceEmbedding.model_name == model_name)
    )
    emb: dict[int, list[np.ndarray]] = {}
    for r in rows:
        emb.setdefault(r.student_id, []).append(np.frombuffer(r.vector, dtype=np.float32))
    return Gallery(emb)


def mark_present_auto(db: Session, session_id: int, student_id: int, score: float, when: datetime,
                      video_time_s: float | None = None) -> bool:
    """Create an automatic 'present' record. Never overwrites an existing record
    (a teacher's manual decision always wins). Returns True if a record was created."""
    exists = db.scalar(
        select(AttendanceRecord.id).where(AttendanceRecord.session_id == session_id, AttendanceRecord.student_id == student_id)
    )
    if exists:
        return False
    try:
        with db.begin_nested():  # savepoint: a duplicate must not undo the rest of this frame
            db.add(
                AttendanceRecord(
                    session_id=session_id,
                    student_id=student_id,
                    status=AttendanceStatus.present,
                    method=AttendanceMethod.auto,
                    similarity=round(score, 4),
                    recognized_at=when,
                    video_time_s=None if video_time_s is None else round(video_time_s, 1),
                )
            )
    except IntegrityError:  # a concurrent insert (e.g. teacher's manual mark) hit the unique constraint
        return False
    _emit(db, "attendance.present", f"attendance:present:session={session_id}:student={student_id}",
          {"session_id": session_id, "student_id": student_id, "method": "auto", "similarity": round(score, 4)})
    # Uncertain sightings of this student no longer need a human decision.
    for rv in db.scalars(
        select(RecognitionReview).where(
            RecognitionReview.session_id == session_id,
            RecognitionReview.candidate_student_id == student_id,
            RecognitionReview.status == ReviewStatus.pending,
        )
    ):
        rv.status = ReviewStatus.superseded
        rv.resolved_at = when
    return True


def upsert_review(db: Session, session_id: int, result: MatchResult, reason: str, crop_path: str | None,
                  embedding: np.ndarray | None = None, video_time_s: float | None = None,
                  observations: int | None = None, model_name: str | None = None) -> bool:
    """Keep at most one pending review per candidate student per session (the best-scoring one).
    Returns True if the supplied crop was stored (caller deletes it otherwise)."""
    assert result.student_id is not None
    has_record = db.scalar(
        select(AttendanceRecord.id).where(
            AttendanceRecord.session_id == session_id, AttendanceRecord.student_id == result.student_id
        )
    )
    if has_record:
        return False
    rv = db.scalar(
        select(RecognitionReview).where(
            RecognitionReview.session_id == session_id,
            RecognitionReview.candidate_student_id == result.student_id,
            RecognitionReview.status == ReviewStatus.pending,
        )
    )
    emb = None if embedding is None else np.asarray(embedding, np.float32).tobytes()
    vt = None if video_time_s is None else round(video_time_s, 1)
    if rv is None:
        db.add(
            RecognitionReview(
                session_id=session_id,
                candidate_student_id=result.student_id,
                similarity=round(result.score, 4),
                second_similarity=round(result.second_score, 4),
                reason=reason,
                crop_path=crop_path,
                embedding=emb,
                model_name=model_name,
                video_time_s=vt,
                observations=observations,
            )
        )
        return True
    if result.score > rv.similarity:
        _delete_file(rv.crop_path)
        rv.similarity = round(result.score, 4)
        rv.second_similarity = round(result.second_score, 4)
        rv.reason = reason
        rv.crop_path = crop_path
        rv.embedding, rv.video_time_s, rv.observations = emb, vt, observations
        rv.model_name = model_name or rv.model_name
        return True
    return False


def resolve_review(db: Session, review: RecognitionReview, confirm: bool, note: str | None = None,
                   add_reference: bool = False) -> bool:
    """Confirm or reject an uncertain match. With add_reference, a confirmed camera face is also
    stored as an extra reference for the student (origin 'camera_confirmed'), which improves
    recognition from that classroom camera in later sessions. Returns True if one was added."""
    now = utcnow()
    review.status = ReviewStatus.confirmed if confirm else ReviewStatus.rejected
    review.resolved_at = now
    if confirm:
        rec = db.scalar(
            select(AttendanceRecord).where(
                AttendanceRecord.session_id == review.session_id,
                AttendanceRecord.student_id == review.candidate_student_id,
            )
        )
        if rec is None:
            db.add(
                AttendanceRecord(
                    session_id=review.session_id,
                    student_id=review.candidate_student_id,
                    status=AttendanceStatus.present,
                    method=AttendanceMethod.review,
                    similarity=review.similarity,
                    recognized_at=review.created_at,
                    video_time_s=review.video_time_s,
                    note=note,
                )
            )
            _emit(db, "attendance.present", f"attendance:present:session={review.session_id}:student={review.candidate_student_id}",
                  {"session_id": review.session_id, "student_id": review.candidate_student_id, "method": "review"})
    added = False
    if confirm and add_reference and review.embedding and review.model_name:
        vec = np.frombuffer(review.embedding, np.float32)
        db.add(FaceEmbedding(student_id=review.candidate_student_id, vector=vec.tobytes(), dim=int(vec.shape[0]),
                             model_name=review.model_name, det_score=1.0, image_path=None,
                             origin="camera_confirmed", quality_note=f"confirmed from session {review.session_id}"))
        added = True
    audit(db, "review.confirm" if confirm else "review.reject", "recognition_review", review.id,
          student_id=review.candidate_student_id, similarity=review.similarity, added_reference=added)
    return added


def set_manual_status(db: Session, session_id: int, student_id: int, status: AttendanceStatus, note: str | None) -> AttendanceRecord:
    rec = db.scalar(
        select(AttendanceRecord).where(AttendanceRecord.session_id == session_id, AttendanceRecord.student_id == student_id)
    )
    old = rec.status.value if rec else None
    if rec is None:
        rec = AttendanceRecord(session_id=session_id, student_id=student_id, status=status, method=AttendanceMethod.manual, note=note)
        db.add(rec)
    else:
        rec.status, rec.method, rec.note = status, AttendanceMethod.manual, note
    audit(db, "attendance.manual", "class_session", session_id, student_id=student_id, old=old, new=status.value)
    import uuid as _uuid

    _emit(db, "attendance.changed", f"attendance:manual:{_uuid.uuid4().hex}",
          {"session_id": session_id, "student_id": student_id, "old": old, "new": status.value})
    return rec


def pending_reviews(db: Session, session_id: int) -> list[RecognitionReview]:
    return list(
        db.scalars(
            select(RecognitionReview)
            .where(RecognitionReview.session_id == session_id, RecognitionReview.status == ReviewStatus.pending)
            .order_by(RecognitionReview.similarity.desc())
        )
    )


def session_summary(db: Session, cs: ClassSession) -> dict:
    students = enrolled_students(db, cs.course_id)
    records = {
        r.student_id: r for r in db.scalars(select(AttendanceRecord).where(AttendanceRecord.session_id == cs.id))
    }
    reviews = pending_reviews(db, cs.id)
    review_ids = {r.candidate_student_id for r in reviews}
    face_counts = _count_faces(db, [s.id for s in students]) if students else {}

    rows, counts = [], {"present": 0, "absent": 0, "excused": 0, "needs_review": 0, "not_recognized": 0}
    verification = {"auto": "automatic (camera)", "review": "confirmed by teacher",
                    "manual": "set by teacher", "finalize": "set at finalization"}
    for s in students:
        rec = records.get(s.id)
        if rec:
            state = rec.status.value
        elif s.id in review_ids:
            state = "needs_review"
        else:
            state = "not_recognized"
        counts[state] += 1
        rows.append(
            {
                "student_id": s.id,
                "student_number": s.student_number,
                "full_name": s.full_name,
                "state": state,
                "method": rec.method.value if rec else None,
                "similarity": rec.similarity if rec else None,
                "recognized_at": rec.recognized_at if rec else None,
                "video_time_s": rec.video_time_s if rec else None,
                "verification": verification.get(rec.method.value) if rec else
                ("pending teacher review" if state == "needs_review" else None),
                "note": rec.note if rec else None,
                "status_label": status_label(state, rec.method.value if rec else None),
                "enrolled_faces": face_counts.get(s.id, 0),
            }
        )
    return {
        "session_id": cs.id,
        "status": cs.status.value,
        "course": {"id": cs.course.id, "code": cs.course.code, "name": cs.course.name},
        "classroom": cs.classroom.name,
        "attendance_started_at": cs.attendance_started_at,
        "attendance_ended_at": cs.attendance_ended_at,
        "window_minutes": cs.window_minutes,
        "total_enrolled": len(students),
        "counts": counts,
        "attendance_percent": round(100 * counts["present"] / len(students), 1) if students else None,
        "source": ("recorded video: " + Path(cs.video_path).name) if cs.video_path else
                  ("camera: " + cs.classroom.camera.name if cs.classroom.camera else "no camera"),
        "recording_started_at": cs.recording_started_at,
        "pipeline": {
            "frames_processed": cs.frames_processed,
            "faces_seen": cs.faces_seen,
            "faces_rejected_quality": cs.faces_rejected_quality,
            "last_error": cs.last_error,
        },
        "students": rows,
    }


STATUS_LABELS = {
    ("present", "auto"): "Present",
    ("present", "review"): "Manually confirmed",
    ("present", "manual"): "Manually confirmed",
    ("absent", "finalize"): "Absent after finalization",
    ("absent", "manual"): "Absent (set by teacher)",
    ("excused", None): "Excused",
    ("needs_review", None): "Pending verification",
    ("not_recognized", None): "Not automatically recognized",
}


def status_label(state: str, method: str | None) -> str:
    return STATUS_LABELS.get((state, method)) or STATUS_LABELS.get((state, None)) or state


class FinalizeError(Exception):
    pass


def finalize_session(db: Session, cs: ClassSession, mark_unrecognized_absent: bool, delete_crops: bool) -> int:
    """Lock the attendance list. Refuses while reviews are pending, so an uncertain
    student is never silently turned into an absence. Returns number marked absent."""
    from app.models import SessionStatus

    if cs.status != SessionStatus.reviewing:
        raise FinalizeError(f"session is '{cs.status.value}'; stop attendance before finalizing")
    if pending_reviews(db, cs.id):
        raise FinalizeError("resolve all pending recognition reviews first")

    marked = 0
    if mark_unrecognized_absent:
        have = set(db.scalars(select(AttendanceRecord.student_id).where(AttendanceRecord.session_id == cs.id)))
        for s in enrolled_students(db, cs.course_id):
            if s.id not in have:
                db.add(AttendanceRecord(session_id=cs.id, student_id=s.id, status=AttendanceStatus.absent,
                                        method=AttendanceMethod.finalize))
                marked += 1
    if delete_crops:
        for rv in db.scalars(select(RecognitionReview).where(RecognitionReview.session_id == cs.id)):
            _delete_file(rv.crop_path)
            rv.crop_path = None
    cs.status = SessionStatus.finalized
    cs.finalized_at = utcnow()
    audit(db, "session.finalize", "class_session", cs.id, marked_absent=marked)
    _emit(db, "attendance.finalized", f"attendance:finalized:session={cs.id}", {"session_id": cs.id, "marked_absent": marked})
    return marked


def _count_faces(db: Session, ids: list[int]) -> dict[int, int]:
    from sqlalchemy import func

    return dict(
        db.execute(
            select(FaceEmbedding.student_id, func.count(FaceEmbedding.id))
            .where(FaceEmbedding.student_id.in_(ids))
            .group_by(FaceEmbedding.student_id)
        ).all()
    )


def _delete_file(path: str | None) -> None:
    if path:
        Path(path).unlink(missing_ok=True)
