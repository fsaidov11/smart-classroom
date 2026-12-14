"""Teacher workflow: sessions, start/stop recognition, review, corrections, export."""
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_runners
from app.attendance import service
from app.attendance.runner import RunnerManager, StartError, process_photo
from app.vision.engine import get_face_engine
from app.config import Settings, get_settings
from app.db import get_db
from app.models import ClassSession, Classroom, Course, Enrollment, RecognitionReview, ReviewStatus, SessionStatus, Student
from app.attendance.export import to_csv, to_pdf
from app.schemas import FinalizeIn, ManualIn, ResolveIn, ReviewOut, SessionIn, SessionOut, SessionPatch, StartIn

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".dav", ".ts", ".m4v"}

router = APIRouter()


def _session(db: Session, session_id: int) -> ClassSession:
    cs = db.get(ClassSession, session_id)
    if cs is None:
        raise HTTPException(404, "session not found")
    return cs


@router.post("/sessions", response_model=SessionOut, status_code=201)
def create_session(body: SessionIn, db: Session = Depends(get_db)):
    if db.get(Course, body.course_id) is None:
        raise HTTPException(404, "course not found")
    if db.get(Classroom, body.classroom_id) is None:
        raise HTTPException(404, "classroom not found")
    _check_video(body.video_path)
    cs = ClassSession(**body.model_dump())
    db.add(cs)
    db.commit()
    return cs


def _check_video(path: str | None) -> None:
    if path and not Path(path).is_file():
        raise HTTPException(422, f"video file not found on the server: {path}")


@router.patch("/sessions/{session_id}", response_model=SessionOut)
def update_session(session_id: int, body: SessionPatch, db: Session = Depends(get_db),
                   runners: RunnerManager = Depends(get_runners)):
    cs = _session(db, session_id)
    if runners.is_running(session_id):
        raise HTTPException(409, "stop attendance before changing the session")
    changes = body.model_dump(exclude_unset=True)
    if "video_path" in changes:
        changes["video_path"] = changes["video_path"] or None
        _check_video(changes["video_path"])
    for k, v in changes.items():
        setattr(cs, k, v)
    service.audit(db, "session.update", "class_session", cs.id, fields=sorted(changes))
    db.commit()
    return cs


@router.post("/sessions/{session_id}/video", response_model=SessionOut)
def upload_video(session_id: int, video: UploadFile = File(...), db: Session = Depends(get_db),
                 settings: Settings = Depends(get_settings), runners: RunnerManager = Depends(get_runners)):
    """Upload a lesson recording (mp4, mov, avi, mkv, Dahua .dav ...) to analyse instead of the
    live camera. Stored in the private data folder."""
    import shutil

    cs = _session(db, session_id)
    if runners.is_running(session_id):
        raise HTTPException(409, "stop attendance before replacing the video")
    ext = Path(video.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(422, f"unsupported video type '{ext}' (use one of {', '.join(sorted(VIDEO_EXT))})")
    d = settings.private_dir / "videos"
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"session_{session_id}{ext}"
    with open(dest, "wb") as fh:
        shutil.copyfileobj(video.file, fh, 1024 * 1024)
    cs.video_path = str(dest)
    service.audit(db, "session.video_upload", "class_session", cs.id, file=video.filename, bytes=dest.stat().st_size)
    db.commit()
    return cs


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(course_id: int | None = None, db: Session = Depends(get_db)):
    stmt = select(ClassSession).order_by(ClassSession.id.desc())
    if course_id is not None:
        stmt = stmt.where(ClassSession.course_id == course_id)
    return list(db.scalars(stmt))


@router.post("/sessions/{session_id}/attendance/start", response_model=SessionOut)
def start_attendance(session_id: int, body: StartIn | None = None, db: Session = Depends(get_db),
                     runners: RunnerManager = Depends(get_runners), settings: Settings = Depends(get_settings)):
    _session(db, session_id)
    minutes = (body.window_minutes if body and body.window_minutes else None) or settings.default_window_minutes
    if minutes > settings.max_window_minutes:
        raise HTTPException(422, f"window_minutes must be <= {settings.max_window_minutes}")
    try:
        runners.start(session_id, minutes)
    except StartError as e:
        raise HTTPException(409, str(e))
    db.expire_all()
    return _session(db, session_id)


@router.post("/sessions/{session_id}/attendance/stop", response_model=SessionOut)
def stop_attendance(session_id: int, db: Session = Depends(get_db), runners: RunnerManager = Depends(get_runners)):
    _session(db, session_id)
    if not runners.stop(session_id):
        raise HTTPException(409, "attendance is not running for this session")
    db.expire_all()
    return _session(db, session_id)


@router.post("/sessions/{session_id}/attendance/photo")
def attendance_from_photo(session_id: int, image: UploadFile = File(...), runners: RunnerManager = Depends(get_runners)):
    """Upload a classroom or group photo to mark recognised students present."""
    if runners.is_running(session_id):
        raise HTTPException(409, "stop the camera window before adding a photo")
    raw = image.file.read(25 * 1024 * 1024 + 1)
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(413, "image larger than 25 MB")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "file is not a readable image")
    try:
        return process_photo(session_id, frame, get_face_engine())
    except StartError as e:
        raise HTTPException(409 if "not found" not in str(e) else 404, str(e))


@router.get("/sessions/{session_id}/attendance")
def attendance_summary(session_id: int, db: Session = Depends(get_db)):
    return service.session_summary(db, _session(db, session_id))


@router.put("/sessions/{session_id}/attendance/{student_id}")
def set_attendance(session_id: int, student_id: int, body: ManualIn, db: Session = Depends(get_db)):
    cs = _session(db, session_id)
    if cs.status == SessionStatus.finalized:
        raise HTTPException(409, "session is finalized")
    enrolled = db.scalar(select(Enrollment.id).where(Enrollment.course_id == cs.course_id, Enrollment.student_id == student_id))
    if not enrolled:
        raise HTTPException(404, "student is not enrolled in this course")
    rec = service.set_manual_status(db, session_id, student_id, body.status, body.note)
    # A manual decision answers any open question about this student.
    for rv in db.scalars(select(RecognitionReview).where(
            RecognitionReview.session_id == session_id, RecognitionReview.candidate_student_id == student_id,
            RecognitionReview.status == ReviewStatus.pending)):
        rv.status = ReviewStatus.superseded
    db.commit()
    return {"student_id": student_id, "status": rec.status.value, "method": rec.method.value}


@router.get("/sessions/{session_id}/reviews", response_model=list[ReviewOut])
def list_reviews(session_id: int, db: Session = Depends(get_db)):
    _session(db, session_id)
    out = []
    for rv in service.pending_reviews(db, session_id):
        st = db.get(Student, rv.candidate_student_id)
        out.append(ReviewOut(
            id=rv.id, candidate_student_id=st.id, candidate_name=st.full_name, candidate_number=st.student_number,
            similarity=rv.similarity, second_similarity=rv.second_similarity, reason=rv.reason,
            has_crop=bool(rv.crop_path and Path(rv.crop_path).exists()), created_at=rv.created_at,
            video_time_s=rv.video_time_s, observations=rv.observations))
    return out


@router.get("/reviews/{review_id}/crop")
def review_crop(review_id: int, db: Session = Depends(get_db)):
    rv = db.get(RecognitionReview, review_id)
    if rv is None or not rv.crop_path or not Path(rv.crop_path).exists():
        raise HTTPException(404, "no image for this review")
    return FileResponse(rv.crop_path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/reviews/{review_id}/resolve")
def resolve(review_id: int, body: ResolveIn, db: Session = Depends(get_db)):
    rv = db.get(RecognitionReview, review_id)
    if rv is None:
        raise HTTPException(404, "review not found")
    if rv.status != ReviewStatus.pending:
        raise HTTPException(409, f"review already {rv.status.value}")
    added = service.resolve_review(db, rv, body.confirm, body.note, add_reference=body.add_reference)
    db.commit()
    return {"id": rv.id, "status": rv.status.value, "reference_added": added}


@router.post("/sessions/{session_id}/finalize", response_model=SessionOut)
def finalize(session_id: int, body: FinalizeIn, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    cs = _session(db, session_id)
    try:
        service.finalize_session(db, cs, body.mark_unrecognized_absent, settings.delete_review_crops_on_finalize)
    except service.FinalizeError as e:
        raise HTTPException(409, str(e))
    db.commit()
    return cs


@router.get("/sessions/{session_id}/attendance.csv")
def export_csv(session_id: int, db: Session = Depends(get_db)):
    summary = service.session_summary(db, _session(db, session_id))
    name = f"attendance_{summary['course']['code']}_session{session_id}.csv"
    return StreamingResponse(iter(["\ufeff" + to_csv(summary)]), media_type="text/csv",  # BOM: Excel reads UTF-8
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/sessions/{session_id}/attendance.pdf")
def export_pdf(session_id: int, db: Session = Depends(get_db)):
    summary = service.session_summary(db, _session(db, session_id))
    try:
        pdf = to_pdf(summary)
    except RuntimeError as e:
        raise HTTPException(501, str(e))
    name = f"attendance_{summary['course']['code']}_session{session_id}.pdf"
    return StreamingResponse(iter([pdf]), media_type="application/pdf",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})
