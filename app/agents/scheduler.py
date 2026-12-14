"""Starts scheduled exams and classes on time (checked every 20 s). Each one ends by itself after its length,
so a class that ends at 10:30 frees the room for an exam set at 10:30 ("exam right after the class")."""
from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timedelta

from sqlalchemy import select

log = logging.getLogger(__name__)
GRACE_MIN = 10  # a start missed by up to 10 minutes (server busy, room still busy) is still made


def weekdays_of(item) -> list[int]:
    return [int(x) for x in (item.weekdays or "").split(",") if x.strip().isdigit()]


def occurrence_on(item, day: date) -> datetime | None:
    """When the item starts on that day, or None."""
    first = item.start_local
    if day < first.date():
        return None
    wd = weekdays_of(item)
    if not wd and day != first.date():
        return None
    if wd and day.weekday() not in wd:
        return None
    return datetime.combine(day, first.time())


def next_start(item, now: datetime) -> datetime | None:
    for i in range(0, 15):
        d = now.date() + timedelta(days=i)
        st = occurrence_on(item, d)
        if st is None:
            continue
        if st + timedelta(minutes=item.minutes) <= now:
            continue
        if item.last_run_date == d.isoformat():
            continue
        return st
    return None


def due(item, now: datetime) -> datetime | None:
    st = occurrence_on(item, now.date())
    if st is None or item.last_run_date == now.date().isoformat():
        return None
    return st if st <= now < st + timedelta(minutes=GRACE_MIN) else None


class Scheduler:
    def __init__(self, exam_agent, activity_agent, interval_s: float = 20.0) -> None:
        self.exam_agent, self.activity_agent, self.interval_s = exam_agent, activity_agent, interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)

    def start(self) -> "Scheduler":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.tick(datetime.now())
            except Exception:  # never stop the loop
                log.exception("scheduler tick failed")

    def tick(self, now: datetime) -> list[dict]:
        from fastapi import HTTPException
        from app.api.quick import RoomBusy, start_in_room
        from app.db import new_session
        from app.models import ScheduleItem
        started = []
        db = new_session()
        try:
            for item in db.scalars(select(ScheduleItem).where(ScheduleItem.active.is_(True))):
                st = due(item, now)
                if st is None:
                    continue
                left = int((st + timedelta(minutes=item.minutes) - now).total_seconds() // 60)
                if left < 5:
                    continue
                try:
                    out = start_in_room(db, item.classroom_id, item.kind, mentor=item.mentor, course_id=item.course_id,
                                        minutes=left, exam_agent=self.exam_agent, activity_agent=self.activity_agent,
                                        title=f"{item.title} · {now:%d %b %H:%M}")
                except RoomBusy as e:
                    item.last_result = f"Waiting: {e}"
                    db.commit()
                    continue
                except HTTPException as e:
                    item.last_result = f"Not started: {e.detail}"
                    item.last_run_date = now.date().isoformat()
                    db.commit()
                    continue
                item.last_run_date = now.date().isoformat()
                item.last_result = f"Started {now:%d %b %H:%M}: {out['name']}"
                if not weekdays_of(item):
                    item.active = False  # a one-off is done
                db.commit()
                started.append(out)
                log.info("Schedule: started %s %s in room %s", item.kind, out["name"], item.classroom_id)
        finally:
            db.close()
        return started
