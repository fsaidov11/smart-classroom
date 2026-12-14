from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Course, Enrollment, Student
from app.providers.base import CourseRecord, EnrollmentRecord, StudentRecord


class ManualDataProvider:
    """The platform's own tables (records created by administrators, the photo import or the
    CLI). Reading them through the provider interface lets exports and future integrations use
    one code path; syncing it onto itself is a no-op."""

    name = "manual"

    def __init__(self, db: Session) -> None:
        self.db = db

    def students(self) -> list[StudentRecord]:
        return [StudentRecord(external_id=s.external_id or f"local:{s.id}", student_number=s.student_number,
                              full_name=s.full_name, institution=s.institution, active=s.active)
                for s in self.db.scalars(select(Student).where(Student.data_source == self.name))]

    def courses(self) -> list[CourseRecord]:
        return [CourseRecord(external_id=c.external_id or f"local:{c.id}", code=c.code, name=c.name,
                             teacher_name=c.teacher_name, term=c.term)
                for c in self.db.scalars(select(Course).where(Course.data_source == self.name))]

    def enrollments(self) -> list[EnrollmentRecord]:
        st = {s.id: s.external_id or f"local:{s.id}" for s in self.db.scalars(select(Student))}
        co = {c.id: c.external_id or f"local:{c.id}" for c in self.db.scalars(select(Course))}
        return [EnrollmentRecord(co[e.course_id], st[e.student_id])
                for e in self.db.scalars(select(Enrollment).where(Enrollment.data_source == self.name))]
