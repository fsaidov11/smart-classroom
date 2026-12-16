import logging
import re
from contextlib import asynccontextmanager
import threading
from functools import partial
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.agents.activity.service import ActivityAgent
from app.agents.base import LoopRegistry
from app.agents.exam.service import ExamAgent, purge_expired_evidence
from app.api import activity, admin, attendance, exam, members, quick, reports, schedule, system, dahua
from app.api.deps import current_role, require
from app.attendance.runner import RunnerManager, recover_interrupted_sessions
from app.config import get_settings
from app.dahua import close_dss_client
from app.db import init_db, new_session
from app.vision.observe import build_observer
from app.vision.sources import get_hub, open_frame_source

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smart_classroom")
STATIC = Path(__file__).parent / "static"


def _recover_agents() -> None:
    """Runs left 'running'/'monitoring' by a crash or restart have no thread any more."""
    from sqlalchemy import select

    from app.models import ActivityRun, ExamSession, ExamStatus, RunStatus, utcnow

    db = new_session()
    try:
        for r in db.scalars(select(ActivityRun).where(ActivityRun.status == RunStatus.running)):
            r.status, r.ended_at, r.last_error = RunStatus.finished, utcnow(), "interrupted by a server restart"
        for e in db.scalars(select(ExamSession).where(ExamSession.status == ExamStatus.monitoring)):
            e.status, e.last_error = ExamStatus.scheduled, "monitoring interrupted by a server restart; start it again"
        purge_expired_evidence(db)
        db.commit()
    finally:
        db.close()


@asynccontextmanager
def _preload_models() -> None:
    """Load and warm up the exam models once (detector, faces, pose, second look) in the background."""
    import time as _time
    import numpy as _np
    t0 = _time.time()
    try:
        ob = build_observer(include_body_pose=True, hand_scan=True, embed=True)
        ob.observe(_np.full((1520, 2688, 3), 128, _np.uint8), 0.0)  # first run compiles the CoreML/CUDA graphs
        log.info("Vision models ready in %.1f s", _time.time() - t0)
    except Exception as exc:  # the first exam will load them instead
        log.warning("Model preload skipped: %s", exc)


async def lifespan(app: FastAPI):
    init_db()
    n = recover_interrupted_sessions()
    if n:
        log.warning("%d attendance session(s) were running during the last shutdown; moved to review", n)
    _recover_agents()
    if get_settings().api_key == "change-me":
        log.warning("SC_API_KEY is still the default 'change-me'. Set real keys in .env")
    registry = LoopRegistry()
    app.state.runners = RunnerManager(source_factory=partial(open_frame_source, consumer="attendance"))
    app.state.activity = ActivityAgent(registry, partial(open_frame_source, consumer="activity"),
                                       partial(build_observer, include_body_pose=True, hand_scan=True))
    app.state.exam = ExamAgent(registry, partial(open_frame_source, consumer="exam"),
                              partial(build_observer, include_body_pose=True, hand_scan=True),  # hands: photo posture, hidden hands, mouse vs phone
                              detail_observer_factory=partial(build_observer, include_body_pose=True, phone_detail=True, hand_scan=True))
    app.state.registry = registry
    try:  # old exam recordings go after their keep time
        from app.proctor.recording import purge_old_recordings
        n_rec = purge_old_recordings(get_settings().exam_recording_keep_days)
        if n_rec:
            log.info("Removed %d old exam recording(s)", n_rec)
    except Exception as exc:  # never block the start
        log.warning("Recording purge skipped: %s", exc)
    if get_settings().run_scheduler:  # scheduled exams and classes start by themselves
        from app.agents.scheduler import Scheduler
        app.state.scheduler = Scheduler(app.state.exam, app.state.activity).start()
    if get_settings().preload_models:
        threading.Thread(target=_preload_models, name="preload-models", daemon=True).start()
    try:
        yield
    finally:
        app.state.runners.stop_all()
        registry.stop_all()
        get_hub().stop_all()
        await run_in_threadpool(close_dss_client)


app = FastAPI(title="Smart Classroom", version="0.3.0", lifespan=lifespan,
              description="Attendance, classroom activity analysis and exam invigilation agents.")


def admin_writes(request: Request, role: str = Depends(current_role)) -> None:
    """Administration data: every role may read it, only administrators may change it."""
    if request.method != "GET" and role != "admin":
        raise HTTPException(403, f"the '{role}' role cannot change administration data")


REVIEW_WRITES = re.compile(r"^/api/(alerts/\d+/review|exams/\d+/tracks/\d+/(identity|staff))$")
LIVE_VIEW = re.compile(r"^/api/exams/\d+/(snapshot\.jpg|live\.mjpg)$")  # the live exam camera: mentors only


def exam_access(request: Request, role: str = Depends(current_role)) -> None:
    """Exams: everyone who signs in with a key may read them (reports, review, evidence, recordings)
    and review alerts (decide, fix a name, mark the mentor). The live exam camera, starting, stopping and
    the rules stay with exam mentors and administrators."""
    path = request.url.path
    if (request.method in ("GET", "HEAD") and not LIVE_VIEW.match(path)) or REVIEW_WRITES.match(path):
        return
    if role not in ("admin", "supervisor"):
        raise HTTPException(403, f"the '{role}' role cannot do this")


app.include_router(admin.router, prefix="/api", tags=["administration"], dependencies=[Depends(admin_writes)])
app.include_router(attendance.router, prefix="/api", tags=["agent 1: attendance"], dependencies=[Depends(require("teacher", "supervisor"))])
app.include_router(activity.router, prefix="/api", tags=["agent 2: classroom activity"], dependencies=[Depends(require("teacher", "supervisor"))])
app.include_router(exam.router, prefix="/api", tags=["agent 3: exam invigilation"], dependencies=[Depends(exam_access)])
app.include_router(quick.router, prefix="/api", tags=["one-click start"], dependencies=[Depends(require("teacher", "supervisor"))])
app.include_router(system.router, prefix="/api", tags=["system"])
app.include_router(members.router, prefix="/api", tags=["people and access keys"])
app.include_router(schedule.router, prefix="/api", tags=["schedule"], dependencies=[Depends(require("teacher", "supervisor"))])
app.include_router(reports.router, prefix="/api", dependencies=[Depends(require("teacher", "supervisor"))])
app.include_router(dahua.router, prefix="/api")


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
@app.get("/proctor", include_in_schema=False)
def web_app():
    """The one web app: rooms, exams, lessons, students, criteria, settings.
    no-store: a browser must never show an older copy (the v0.3 dashboard was cached at "/")."""
    return FileResponse(STATIC / "proctor.html", headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/classic", include_in_schema=False)
def classic():
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/")
