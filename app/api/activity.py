"""Classroom activity analysis (teacher)."""
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.activity.service import ActivityAgent, ActivityError, activity_report
from app.api.deps import get_activity
from app.config import Settings, get_settings
from app.db import get_db
from app.models import ActivityRun, ClassSession

router = APIRouter()


class ActivityStartIn(BaseModel):
    duration_minutes: int = Field(default=90, ge=1)
    window_seconds: int = Field(default=60, ge=10, le=900)
    annotated_video: bool = Field(default=False, description="also write a video with boxes, track numbers and labels")
    door_zones: list[tuple[float, float, float, float]] = Field(
        default=[], description="doorway areas as (x1, y1, x2, y2) fractions of the frame, for entry/exit counting")


@router.post("/sessions/{session_id}/activity/start")
def start(session_id: int, body: ActivityStartIn | None = None, agent: ActivityAgent = Depends(get_activity),
          settings: Settings = Depends(get_settings)):
    body = body or ActivityStartIn()
    if body.duration_minutes > settings.activity_max_minutes:
        raise HTTPException(422, f"duration_minutes must be <= {settings.activity_max_minutes}")
    try:
        run_id = agent.start(session_id, body.duration_minutes, body.window_seconds,
                             annotated_video=body.annotated_video, door_zones=body.door_zones or None)
    except ActivityError as e:
        raise HTTPException(409 if "not found" not in str(e) else 404, str(e))
    return {"run_id": run_id, "running": True}


@router.post("/sessions/{session_id}/activity/stop")
def stop(session_id: int, agent: ActivityAgent = Depends(get_activity)):
    if not agent.stop(session_id):
        raise HTTPException(409, "classroom activity analysis is not running for this session")
    return {"running": False}


@router.get("/sessions/{session_id}/activity")
def report(session_id: int, db: Session = Depends(get_db), agent: ActivityAgent = Depends(get_activity)):
    if db.get(ClassSession, session_id) is None:
        raise HTTPException(404, "session not found")
    return activity_report(db, session_id, agent.running(session_id))


@router.get("/sessions/{session_id}/activity/runs/{run_id}/video")
def run_video(session_id: int, run_id: int, db: Session = Depends(get_db)):
    run = db.get(ActivityRun, run_id)
    if run is None or run.session_id != session_id or not run.annotated_video_path \
            or not Path(run.annotated_video_path).exists():
        raise HTTPException(404, "no annotated video for this run")
    return FileResponse(run.annotated_video_path, media_type="video/mp4", headers={"Cache-Control": "no-store"})


class NotesIn(BaseModel):
    language: str = Field("auto", pattern="^(auto|tg|ru|en|uz)$")


@router.get("/sessions/{session_id}/report.pdf")
def lesson_report_pdf(session_id: int, lang: str | None = None, db: Session = Depends(get_db)):
    """A one-page formal PDF for the administration (lang: en, ru or tg; default: the main report language)."""
    from app.models import ClassSession
    from app.reports.pdf import class_report_html, lang_or_default, pdf_response
    if db.get(ClassSession, session_id) is None:
        raise HTTPException(404, "session not found")
    lg = lang_or_default(db, lang)
    return pdf_response(class_report_html(db, session_id, lg), f"class_report_{session_id}_{lg}")


@router.get("/sessions/{session_id}/report")
def lesson_report(session_id: int, db: Session = Depends(get_db)):
    """Attendance, behaviour ratings, how long the teacher spoke, and the lesson notes."""
    from app.agents.activity.notes import lesson_report as build
    from app.models import ClassSession
    if db.get(ClassSession, session_id) is None:
        raise HTTPException(404, "session not found")
    return build(db, session_id)


@router.post("/sessions/{session_id}/notes", status_code=202)
def make_notes(session_id: int, body: NotesIn | None = None, db: Session = Depends(get_db)):
    """(Re)make the notes from the lesson's recorded sound, or from its video file."""
    from app.agents.activity.notes import WORKER, lesson_audio_files
    from app.models import ClassSession
    cs = db.get(ClassSession, session_id)
    if cs is None:
        raise HTTPException(404, "session not found")
    if not lesson_audio_files(session_id) and not (cs.video_path and Path(cs.video_path).exists()):
        raise HTTPException(409, "no sound was recorded for this lesson")
    WORKER.submit(session_id, (body or NotesIn()).language)
    return {"queued": True}


@router.get("/sessions/{session_id}/audio/{name}")
def lesson_audio(session_id: int, name: str):
    from app.proctor.recording import exam_dir
    if "/" in name or "\\" in name or ".." in name or not name.endswith(".m4a"):
        raise HTTPException(404, "not found")
    path = exam_dir(session_id, "class") / name
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="audio/mp4", filename=name)
