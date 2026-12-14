from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.attendance.service import audit
from app.models import Course, Enrollment, Student


class ProviderNotConfigured(RuntimeError):
    pass


@dataclass(frozen=True)
class StudentRecord:
    external_id: str
    student_number: str
    full_name: str
    institution: str | None = None
    active: bool = True


@dataclass(frozen=True)
class CourseRecord:
    external_id: str
    code: str
    name: str
    teacher_name: str | None = None
    term: str | None = None


@dataclass(frozen=True)
class EnrollmentRecord:
    course_external_id: str
    student_external_id: str


class DataProvider(Protocol):
    name: str  # stored in data_source, e.g. "manual", "university"

    def students(self) -> list[StudentRecord]: ...

    def courses(self) -> list[CourseRecord]: ...

    def enrollments(self) -> list[EnrollmentRecord]: ...


@dataclass
class SyncReport:
    provider: str
    students_created: int = 0
    students_updated: int = 0
    students_deactivated: int = 0
    courses_created: int = 0
    courses_updated: int = 0
    enrollments_added: int = 0
    enrollments_missing_upstream: list[str] = field(default_factory=list)  # reported, not deleted
    conflicts: list[str] = field(default_factory=list)


def _find(db: Session, model, source: str, external_id: str, natural_col, natural_val):
    obj = db.scalar(select(model).where(model.data_source == source, model.external_id == external_id))
    if obj is None:
        obj = db.scalar(select(model).where(natural_col == natural_val))
        if obj is not None and obj.external_id and (obj.data_source, obj.external_id) != (source, external_id):
            return obj, True  # same number/code already linked to a different upstream record
    return obj, False


def sync(db: Session, provider: DataProvider, deactivate_missing: bool = False) -> SyncReport:
    """Upsert provider records. Safe to run repeatedly (idempotent)."""
    rep = SyncReport(provider.name)
    src = provider.name
    st_by_ext: dict[str, Student] = {}
    for r in provider.students():
        st, conflict = _find(db, Student, src, r.external_id, Student.student_number, r.student_number)
        if conflict:
            rep.conflicts.append(f"student number {r.student_number} is linked to another record; skipped")
            continue
        if st is None:
            st = Student(student_number=r.student_number, full_name=r.full_name, institution=r.institution,
                         active=r.active, data_source=src, external_id=r.external_id)
            db.add(st)
            rep.students_created += 1
        else:
            changed = (st.full_name, st.student_number, st.institution, st.active) != \
                      (r.full_name, r.student_number, r.institution if r.institution is not None else st.institution, r.active)
            st.full_name, st.student_number, st.active = r.full_name, r.student_number, r.active
            if r.institution is not None:
                st.institution = r.institution
            st.data_source, st.external_id = src, r.external_id
            rep.students_updated += int(changed)
        st_by_ext[r.external_id] = st
    db.flush()
    if deactivate_missing:
        for st in db.scalars(select(Student).where(Student.data_source == src, Student.active.is_(True))):
            if st.external_id not in st_by_ext:
                st.active = False  # attendance history and faces stay
                rep.students_deactivated += 1

    c_by_ext: dict[str, Course] = {}
    for r in provider.courses():
        c, conflict = _find(db, Course, src, r.external_id, Course.code, r.code)
        if conflict:
            rep.conflicts.append(f"course code {r.code} is linked to another record; skipped")
            continue
        if c is None:
            c = Course(code=r.code, name=r.name, teacher_name=r.teacher_name, term=r.term, data_source=src,
                       external_id=r.external_id)
            db.add(c)
            rep.courses_created += 1
        else:
            changed = (c.code, c.name, c.teacher_name, c.term) != (r.code, r.name, r.teacher_name, r.term)
            c.code, c.name, c.teacher_name, c.term = r.code, r.name, r.teacher_name, r.term
            c.data_source, c.external_id = src, r.external_id
            rep.courses_updated += int(changed)
        c_by_ext[r.external_id] = c
    db.flush()

    upstream = set()
    for e in provider.enrollments():
        c, st = c_by_ext.get(e.course_external_id), st_by_ext.get(e.student_external_id)
        if c is None or st is None:
            rep.conflicts.append(f"enrollment {e.course_external_id}/{e.student_external_id}: unknown course or student")
            continue
        upstream.add((c.id, st.id))
        if not db.scalar(select(Enrollment.id).where(Enrollment.course_id == c.id, Enrollment.student_id == st.id)):
            db.add(Enrollment(course_id=c.id, student_id=st.id, data_source=src))
            rep.enrollments_added += 1
    for en in db.scalars(select(Enrollment).where(Enrollment.data_source == src)):
        if en.course_id in {c.id for c in c_by_ext.values()} and (en.course_id, en.student_id) not in upstream:
            rep.enrollments_missing_upstream.append(f"course {en.course_id} / student {en.student_id}")
    audit(db, "provider.sync", "provider", None, **{k: v for k, v in rep.__dict__.items() if not isinstance(v, list)},
          conflicts=len(rep.conflicts))
    db.commit()
    return rep
