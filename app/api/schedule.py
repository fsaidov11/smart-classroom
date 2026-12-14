"""The schedule: exams and classes that start by themselves in a room."""
from __future__ import annotations

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.scheduler import next_start, weekdays_of
from app.attendance.service import audit
from app.db import get_db
from app.models import Classroom, ScheduleItem

router = APIRouter()
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


class ScheduleIn(BaseModel):
    classroom_id: int
    kind: str = Field(pattern="^(exam|class)$")
    title: str = Field(min_length=1, max_length=120)
    start_local: datetime  # local time, e.g. 2026-12-16T09:00
    minutes: int = Field(90, ge=5, le=480)
    weekdays: list[int] = Field(default_factory=list)  # 0 = Monday … 6 = Sunday; empty = once
    course_id: int | None = None
    mentor: str | None = Field(None, max_length=200)


def _out(db: Session, it: ScheduleItem) -> dict:
    room = db.get(Classroom, it.classroom_id)
    nxt = next_start(it, datetime.now()) if it.active else None
    wd = weekdays_of(it)
    return {"id": it.id, "classroom_id": it.classroom_id, "room": room.name if room else "?", "kind": it.kind,
            "title": it.title, "course_id": it.course_id, "mentor": it.mentor, "minutes": it.minutes,
            "start_local": it.start_local.isoformat(timespec="minutes"), "time": it.start_local.strftime("%H:%M"),
            "end_time": (it.start_local + timedelta(minutes=it.minutes)).strftime("%H:%M"),
            "weekdays": wd, "repeat": ", ".join(DAYS[d] for d in wd) if wd else "once",
            "active": it.active, "next": nxt.isoformat(timespec="minutes") if nxt else None,
            "last_result": it.last_result}


@router.get("/schedule")
def list_schedule(db: Session = Depends(get_db)):
    items = [_out(db, it) for it in db.scalars(select(ScheduleItem))]
    return sorted(items, key=lambda x: (x["next"] is None, x["next"] or "", x["room"]))


@router.post("/schedule", status_code=201)
def add(body: ScheduleIn, db: Session = Depends(get_db)):
    if db.get(Classroom, body.classroom_id) is None:
        raise HTTPException(404, "room not found")
    wd = sorted({d for d in body.weekdays if 0 <= d <= 6})
    it = ScheduleItem(classroom_id=body.classroom_id, kind=body.kind, title=body.title.strip(), course_id=body.course_id,
                      mentor=(body.mentor or "").strip() or ("Mentor" if body.kind == "exam" else "Teacher"),
                      start_local=body.start_local.replace(tzinfo=None, second=0, microsecond=0), minutes=body.minutes,
                      weekdays=",".join(map(str, wd)), active=True)
    db.add(it); db.flush()
    audit(db, "schedule.add", "schedule_item", it.id, kind=it.kind)
    db.commit()
    return _out(db, it)


@router.post("/schedule/{item_id}/exam-after", status_code=201)
def exam_after(item_id: int, minutes: int = 60, db: Session = Depends(get_db)):
    """An exam in the same room that starts the minute this class ends, on the same days."""
    it = db.get(ScheduleItem, item_id)
    if it is None:
        raise HTTPException(404, "not found")
    ex = ScheduleItem(classroom_id=it.classroom_id, kind="exam", title=f"Exam after {it.title}"[:120], course_id=it.course_id,
                      mentor=it.mentor, start_local=it.start_local + timedelta(minutes=it.minutes),
                      minutes=max(5, min(480, minutes)), weekdays=it.weekdays, active=True)
    db.add(ex); db.flush()
    audit(db, "schedule.exam_after", "schedule_item", ex.id, after=it.id)
    db.commit()
    return _out(db, ex)


@router.post("/schedule/{item_id}/toggle")
def toggle(item_id: int, db: Session = Depends(get_db)):
    it = db.get(ScheduleItem, item_id)
    if it is None:
        raise HTTPException(404, "not found")
    it.active = not it.active
    db.commit()
    return _out(db, it)


@router.delete("/schedule/{item_id}", status_code=204)
def remove(item_id: int, db: Session = Depends(get_db)):
    it = db.get(ScheduleItem, item_id)
    if it is None:
        raise HTTPException(404, "not found")
    db.delete(it); db.commit()
