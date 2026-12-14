"""Access control: one API key per role (administrator, teacher, exam supervisor).

    admin       everything
    teacher     attendance, classroom activity, reading courses/students/classrooms
    supervisor  exam monitoring, alerts and evidence

Keys are set in .env (SC_API_KEY, SC_TEACHER_KEY, SC_SUPERVISOR_KEY). Each person can also have
their own key (Settings > People): same roles, and they can be blocked one by one.
"""
from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings, get_settings


def current_role(request: Request, x_api_key: str | None = Header(default=None),
                 settings: Settings = Depends(get_settings)) -> str:
    if settings.open_access:
        return "admin"
    key = x_api_key
    if not key and settings.allow_query_key:  # EventSource, <img> and <video> cannot set headers
        key = request.query_params.get("key")
    role = settings.role_for_key(key)
    request.state.member = None
    if role is None and key:
        m = member_for_key(key)
        if m is not None:
            role, request.state.member = m["role"], m
    if role is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-API-Key")
    return role


_SEEN: dict[int, float] = {}


def key_hash(key: str) -> str:
    import hashlib
    return hashlib.sha256(key.encode()).hexdigest()


def member_for_key(key: str) -> dict | None:
    """A person's own key (Settings > People). Blocked or removed people get nothing."""
    import time
    from sqlalchemy import select
    from app.db import new_session
    from app.models import Member, utcnow
    db = new_session()
    try:
        m = db.scalar(select(Member).where(Member.key_hash == key_hash(key), Member.active.is_(True)))
        if m is None:
            return None
        if time.monotonic() - _SEEN.get(m.id, -1e9) > 60:  # last seen, at most once a minute
            _SEEN[m.id] = time.monotonic()
            m.last_seen_at = utcnow()
            db.commit()
        return {"id": m.id, "name": m.name, "role": m.role}
    finally:
        db.close()


def require(*roles: str):
    allowed = {"admin", *roles}

    def dep(role: str = Depends(current_role)) -> str:
        if role not in allowed:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"the '{role}' role cannot do this")
        return role

    return dep


def get_runners(request: Request):
    return request.app.state.runners


def get_activity(request: Request):
    return request.app.state.activity


def get_exam(request: Request):
    return request.app.state.exam
