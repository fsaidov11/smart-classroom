"""Reports for the administration: main report language and the weekly report of classes."""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import AppSetting, Course
from app.reports.pdf import LANG_NAMES, LANGS, lang_or_default, pdf_response, report_language, weekly_data, weekly_report_html

router = APIRouter(tags=["reports"])


class ReportSettings(BaseModel):
    language: str


@router.get("/reports/settings")
def get_report_settings(db: Session = Depends(get_db)):
    faculties = sorted({c.faculty for c in db.scalars(select(Course)) if c.faculty})
    return {"language": report_language(db), "languages": LANG_NAMES, "faculties": faculties}


@router.put("/reports/settings")
def put_report_settings(body: ReportSettings, db: Session = Depends(get_db)):
    if body.language not in LANGS:
        raise HTTPException(422, f"language must be one of {', '.join(LANGS)}")
    s = db.get(AppSetting, "report_language") or AppSetting(key="report_language", value=body.language)
    s.value = body.language
    db.add(s)
    db.commit()
    return {"language": s.value}


def _day(week: str | None) -> date:
    try:
        return date.fromisoformat(week) if week else date.today()
    except ValueError:
        raise HTTPException(422, "week must be a date like 2026-12-14")


@router.get("/reports/weekly")
def weekly(week: str | None = None, faculty: str | None = None, db: Session = Depends(get_db)):
    return weekly_data(db, _day(week), faculty or None)


@router.get("/reports/weekly.pdf")
def weekly_pdf(week: str | None = None, faculty: str | None = None, lang: str | None = Query(None),
               db: Session = Depends(get_db)):
    d = _day(week)
    lg = lang_or_default(db, lang)
    return pdf_response(weekly_report_html(db, d, lg, faculty or None), f"weekly_report_{d.isoformat()}_{lg}")
