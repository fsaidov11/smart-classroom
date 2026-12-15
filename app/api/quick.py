"""One-click start in a room: an exam (proctoring events) or a general class (behaviour ratings).

The mentor or the admin presses one button on the room card and it starts at once: no form, no check-in.
- exam: a new exam named after the room and the time, exam type from the room (a lab = computer lab exam),
  the room's course for names (if one is known), monitoring starts and events are raised from the first minute.
- class: a new lesson for the room's course (or a "General class" course made for the room), and the
  behaviour analysis starts for up to `activity_max_minutes`.
Stop it from its own page, as before.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.activity.service import ActivityError
from app.agents.exam.service import ExamError, ExamModelError
from app.api.deps import current_role, get_activity, get_exam
from app.config import get_settings
from app.db import get_db
from app.models import ClassSession, Classroom, Course, ExamSession, ExamStatus

router = APIRouter()


GENERIC = {"Mentor", "Teacher", "Admin", ""}


class QuickStartIn(BaseModel):
    mode: str = Field(pattern="^(exam|class)$")
    mentor: str | None = Field(None, max_length=200)
    course_id: int | None = None
    minutes: int | None = Field(None, ge=10, le=480)


def _room_course(db: Session, room: Classroom) -> Course | None:
    """The course this room is used for: the latest lesson or exam in it, else a course set to this room."""
    last = db.scalars(select(ClassSession).where(ClassSession.classroom_id == room.id).order_by(ClassSession.id.desc())).first()
    if last:
        return db.get(Course, last.course_id)
    ex = db.scalars(select(ExamSession).where(ExamSession.classroom_id == room.id, ExamSession.course_id.is_not(None))
                    .order_by(ExamSession.id.desc())).first()
    if ex:
        return db.get(Course, ex.course_id)
    return db.scalars(select(Course).where(Course.classroom_id == room.id, Course.active).order_by(Course.id.desc())).first()


def _general_course(db: Session, room: Classroom) -> Course:
    code = f"GEN-{room.code or room.id}"[:50]
    c = db.scalars(select(Course).where(Course.code == code)).first()
    if c is None:
        c = Course(code=code, name=f"General class · {room.name}", classroom_id=room.id)
        db.add(c)
        db.flush()
    return c


def running_class(db: Session, agent, room_id: int) -> dict | None:
    """The general class running in a room now, for the room card."""
    for cs in db.scalars(select(ClassSession).where(ClassSession.classroom_id == room_id).order_by(ClassSession.id.desc()).limit(5)):
        if agent.running(cs.id):
            return {"id": cs.id, "title": cs.title}
    return None


class RoomBusy(Exception):
    pass


def start_in_room(db: Session, room_id: int, mode: str, *, mentor: str, course_id: int | None, minutes: int | None,
                  exam_agent, activity_agent, title: str | None = None) -> dict:
    """Start an exam or a general class in a room now (one-click start and the schedule use this)."""
    room = db.get(Classroom, room_id)
    if room is None:
        raise HTTPException(404, "room not found")
    if room.camera_id is None:
        raise HTTPException(409, "this room has no camera")
    for ex in db.scalars(select(ExamSession).where(ExamSession.classroom_id == room_id, ExamSession.status == ExamStatus.monitoring)):
        if exam_agent.running(ex.id) and not ex.video_path:
            raise RoomBusy(f"an exam is already running in {room.name}: {ex.exam_code}")
    if running_class(db, activity_agent, room_id):
        raise RoomBusy(f"a class is already running in {room.name}")
    now = datetime.now(timezone.utc)
    local = datetime.now().strftime("%d %b %H:%M")
    course = db.get(Course, course_id) if course_id else _room_course(db, room)

    if mode == "exam":
        from app.api.exam import ExamIn, RulesIn, create_exam
        exam_type = "pc_lab" if "lab" in (room.name or "").lower() else "paper"
        out = create_exam(ExamIn(exam_code=(title or f"{room.name} · {local}")[:50], classroom_id=room.id,
                                 course_id=course.id if course else None, supervisor_name=mentor[:200],
                                 duration_minutes=minutes or 180, rules=RulesIn(policy={"exam_type": exam_type})), db)
        try:
            exam_agent.start(out["id"], annotated_video=False, checkin=False)   # just start: no check-in step
        except ExamModelError as e:
            raise HTTPException(503, str(e)) from None
        except ExamError as e:
            raise HTTPException(409, str(e)) from None
        return {"mode": "exam", "id": out["id"], "url": f"#/exam/{out['id']}/live", "name": out["exam_code"],
                "course": course.name if course else None}

    if course is None:
        course = _general_course(db, room)
    cs = ClassSession(course_id=course.id, classroom_id=room.id, title=(title or f"{room.name} · class {local}")[:200],
                      scheduled_start=now, teacher_name=mentor[:200] if mentor not in GENERIC else None)
    db.add(cs)
    db.commit()
    minutes = min(minutes or get_settings().activity_max_minutes, get_settings().activity_max_minutes)
    try:
        activity_agent.start(cs.id, minutes, 60)
    except ActivityError as e:
        raise HTTPException(409, str(e)) from None
    return {"mode": "class", "id": cs.id, "url": f"#/lessons/{cs.id}/activity", "name": cs.title, "course": course.name}


@router.get("/mentors")
def mentor_names(db: Session = Depends(get_db)) -> list[str]:
    """Names to pick from when starting: people with keys, then recent exam mentors and class teachers."""
    from app.models import Member, ScheduleItem
    names: list[str] = []

    def add(n):
        n = (n or "").strip()
        if n and n not in GENERIC and n.lower() not in {x.lower() for x in names} and "claude" not in n.lower():
            names.append(n)
    for m in db.scalars(select(Member).where(Member.active.is_(True)).order_by(Member.name)):
        add(m.name)
    for ex in db.scalars(select(ExamSession).order_by(ExamSession.id.desc()).limit(50)):
        add(ex.supervisor_name)
    for cs in db.scalars(select(ClassSession).order_by(ClassSession.id.desc()).limit(50)):
        add(cs.teacher_name)
    for it in db.scalars(select(ScheduleItem)):
        add(it.mentor)
    for c in db.scalars(select(Course)):
        add(c.teacher_name)
    return names[:30]


@router.post("/rooms/{room_id}/start", status_code=201)
def quick_start(room_id: int, body: QuickStartIn, db: Session = Depends(get_db), role: str = Depends(current_role),
                exam_agent=Depends(get_exam), activity_agent=Depends(get_activity)):
    mentor = (body.mentor or "").strip() or {"admin": "Admin", "supervisor": "Mentor", "teacher": "Teacher"}.get(role, "Mentor")
    try:
        return start_in_room(db, room_id, body.mode, mentor=mentor, course_id=body.course_id, minutes=body.minutes,
                             exam_agent=exam_agent, activity_agent=activity_agent)
    except RoomBusy as e:
        raise HTTPException(409, str(e)) from None
