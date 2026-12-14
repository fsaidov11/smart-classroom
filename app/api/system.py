"""Cross-agent endpoints: who am I, status, live camera view, event feed, retention."""
import asyncio
import base64
import json
import time
from collections.abc import AsyncIterator

import anyio
import cv2
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.exam.service import purge_expired_evidence
from app.api.deps import current_role, require
from app.config import Settings, get_settings
from app.db import get_db, new_session
from app.models import AgentEvent, Camera, Classroom
from app.vision import overlay
from app.vision.sources import get_hub, mask_source

router = APIRouter()

LAYERS_BY_ROLE = {"admin": {"attendance", "activity", "exam"}, "teacher": {"attendance", "activity"},
                  "supervisor": {"exam"}}
PREVIEW_INTERVAL_S = 0.5
PREVIEW_SCOPE_CHECK_S = 5.0


@router.get("/me")
def me(request: Request, role: str = Depends(current_role)):
    m = getattr(request.state, "member", None)
    return {"role": role, "name": m["name"] if m else None, "member_id": m["id"] if m else None}


@router.get("/system/status", dependencies=[Depends(require("teacher", "supervisor"))])
def status(settings: Settings = Depends(get_settings), role: str = Depends(current_role)):
    hub = get_hub()
    return {
        "models": {
            "face": f"insightface/{settings.insightface_model} (camera detector {settings.camera_det_size}px)",
            "objects": f"{settings.yolox_model} (tiles: {settings.detector_tiles})",
            "pose": settings.pose_backend,
        },
        "cameras_streaming": [mask_source(s) for s in hub.active_sources(None if role == "admin" else LAYERS_BY_ROLE[role])],
    }


@router.get("/cameras/{camera_id}/snapshot.jpg", dependencies=[Depends(require("teacher", "supervisor"))])
def snapshot(camera_id: int, agent: str | None = None, db: Session = Depends(get_db),
             role: str = Depends(current_role)):
    """Newest frame of a camera that an agent is currently using, with that agent's boxes.

    Only available while an agent runs: the live view never opens a camera on its own."""
    cam = db.get(Camera, camera_id)
    if cam is None:
        raise HTTPException(404, "camera not found")
    allowed = LAYERS_BY_ROLE[role]
    if agent is not None and agent not in allowed:
        raise HTTPException(403, "this view belongs to another role")
    layers = {agent} if agent else allowed
    assigned = db.scalar(select(Classroom.id).where(Classroom.camera_id == camera_id, Classroom.active).limit(1))
    if not cam.active or assigned is None:
        raise HTTPException(409, "camera is not assigned to an active classroom")
    frame = get_hub().latest(cam.source, layers)
    if frame is None:
        raise HTTPException(409, "no authorized agent is using this camera right now")
    jpeg = overlay.encode_preview(overlay.draw(cam.source, frame, layers))
    if jpeg is None:
        raise HTTPException(502, "could not encode the camera frame")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _classroom_camera(classroom_id: int) -> tuple[int, str] | None:
    with new_session() as db:
        row = db.execute(select(Camera.id, Camera.source).join(Classroom, Classroom.camera_id == Camera.id)
                         .where(Classroom.id == classroom_id, Classroom.active, Camera.active)).one_or_none()
    return (row.id, row.source) if row else None


def _preview_event(status: str, **data: str) -> bytes:
    return (json.dumps({"status": status, **data}) + "\n").encode()


@router.get("/classrooms/{classroom_id}/preview", dependencies=[Depends(require())],
            response_class=StreamingResponse)
def classroom_preview(classroom_id: int, request: Request):
    camera = _classroom_camera(classroom_id)
    if camera is None:
        raise HTTPException(409, "This classroom needs an active camera assignment.")
    return StreamingResponse(_preview_frames(request, classroom_id, camera),
                             media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def _preview_frames(request: Request, classroom_id: int, camera: tuple[int, str]) -> AsyncIterator[bytes]:
    image_source = None
    try:
        image_source = await run_in_threadpool(get_hub().open, camera[1], PREVIEW_INTERVAL_S, consumer="preview")
        verify_at = time.monotonic() + PREVIEW_SCOPE_CHECK_S
        while not await request.is_disconnected():
            if time.monotonic() >= verify_at:
                if await run_in_threadpool(_classroom_camera, classroom_id) != camera:
                    yield _preview_event("ended", message="The classroom camera assignment changed.")
                    return
                verify_at = time.monotonic() + PREVIEW_SCOPE_CHECK_S
            frame = await run_in_threadpool(image_source.next_frame)
            if frame is not None:
                jpeg = await run_in_threadpool(overlay.encode_preview, frame)
                if jpeg is not None:
                    yield _preview_event("live", jpeg=base64.b64encode(jpeg).decode("ascii"))
                else:
                    yield _preview_event("offline", message="Could not encode a frame. Retrying…")
            elif image_source.exhausted:
                yield _preview_event("ended", message="The recording has ended.")
                return
            elif image_source.last_error:
                yield _preview_event("offline", message=f"{image_source.last_error.rstrip('.')}. Retrying…")
            else:
                yield _preview_event("loading", message="Waiting for a camera frame…")
            await asyncio.sleep(PREVIEW_INTERVAL_S)
    except (RuntimeError, OSError, cv2.error):
        yield _preview_event("ended", message="The camera preview could not be opened.")
    finally:
        if image_source is not None:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(image_source.close)


@router.get("/events", dependencies=[Depends(require())])
def events(after_id: int = 0, agent: str | None = None, limit: int = 200, db: Session = Depends(get_db)):
    """Event feed for integrations (e.g. the university portal): poll with the last id you saw."""
    q = select(AgentEvent).where(AgentEvent.id > after_id).order_by(AgentEvent.id).limit(min(limit, 1000))
    if agent:
        q = q.where(AgentEvent.agent == agent)
    return [{"id": e.id, "agent": e.agent, "type": e.type, "key": e.key, "payload": json.loads(e.payload),
             "created_at": e.created_at} for e in db.scalars(q)]


@router.post("/admin/purge-evidence", dependencies=[Depends(require())])
def purge(db: Session = Depends(get_db)):
    n = purge_expired_evidence(db)
    db.commit()
    return {"removed_files": n}
