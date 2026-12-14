"""People and their own access keys (administrator only). A new key is shown once and never stored."""
from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import key_hash, require
from app.attendance.service import audit
from app.db import get_db
from app.models import Member

router = APIRouter(dependencies=[Depends(require())])
ROLES = {"admin": "Admin", "supervisor": "Exam mentor", "teacher": "Teacher"}


class MemberIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    role: str = Field(pattern="^(admin|supervisor|teacher)$")


def _out(m: Member) -> dict:
    return {"id": m.id, "name": m.name, "role": m.role, "role_label": ROLES[m.role], "key_hint": m.key_hint,
            "active": m.active, "created_at": m.created_at, "last_seen_at": m.last_seen_at}


def _new_key() -> str:
    return secrets.token_urlsafe(18)  # 24 characters


def _get(db: Session, member_id: int) -> Member:
    m = db.get(Member, member_id)
    if m is None:
        raise HTTPException(404, "person not found")
    return m


@router.get("/members")
def list_members(db: Session = Depends(get_db)):
    return [_out(m) for m in db.scalars(select(Member).order_by(Member.active.desc(), Member.name))]


@router.post("/members", status_code=201)
def add_member(body: MemberIn, db: Session = Depends(get_db)):
    key = _new_key()
    m = Member(name=body.name.strip(), role=body.role, key_hash=key_hash(key), key_hint=key[-4:], active=True)
    db.add(m); db.flush()
    audit(db, "member.add", "member", m.id, role=m.role)
    db.commit()
    return {**_out(m), "key": key}  # shown once


@router.post("/members/{member_id}/new-key")
def new_key(member_id: int, db: Session = Depends(get_db)):
    m = _get(db, member_id)
    key = _new_key()
    m.key_hash, m.key_hint = key_hash(key), key[-4:]
    audit(db, "member.new_key", "member", m.id)
    db.commit()
    return {**_out(m), "key": key}


@router.post("/members/{member_id}/block")
def block(member_id: int, db: Session = Depends(get_db)):
    m = _get(db, member_id); m.active = False
    audit(db, "member.block", "member", m.id); db.commit()
    return _out(m)


@router.post("/members/{member_id}/unblock")
def unblock(member_id: int, db: Session = Depends(get_db)):
    m = _get(db, member_id); m.active = True
    audit(db, "member.unblock", "member", m.id); db.commit()
    return _out(m)


@router.delete("/members/{member_id}", status_code=204)
def remove(member_id: int, db: Session = Depends(get_db)):
    m = _get(db, member_id)
    audit(db, "member.remove", "member", m.id)
    db.delete(m); db.commit()
