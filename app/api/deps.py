"""Access control: one API key per role (administrator, teacher, exam supervisor).

    admin       everything
    teacher     attendance, classroom activity, reading courses/students/classrooms
    supervisor  exam monitoring, alerts and evidence

Keys are set in .env (SC_API_KEY, SC_TEACHER_KEY, SC_SUPERVISOR_KEY). Per-person accounts with
login are the planned next step; the role checks below stay the same when they arrive.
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
    if role is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-API-Key")
    return role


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
