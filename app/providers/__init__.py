"""Where students, courses and enrollments come from.

    ManualDataProvider      the platform's own tables, edited by administrators (default; works
                            with no university system at all)
    UniversityAPIProvider   placeholder for the university information system. Its endpoints are
                            NOT known yet, so it refuses to run until it is implemented and
                            configured; nothing in the platform depends on it.

Both return the same plain records, and `sync()` writes provider records into the platform's
tables: matched by (data_source, external_id), then by student number / course code, updated in
place, never duplicated. Attendance, faces and exam data are never deleted by a sync; students or
enrollments that disappear from the provider are only deactivated / reported.
"""
from app.providers.base import (
    CourseRecord,
    DataProvider,
    EnrollmentRecord,
    ProviderNotConfigured,
    StudentRecord,
    SyncReport,
    sync,
)
from app.providers.manual import ManualDataProvider
from app.providers.university import UniversityAPIProvider

__all__ = ["CourseRecord", "DataProvider", "EnrollmentRecord", "ManualDataProvider", "ProviderNotConfigured",
           "StudentRecord", "SyncReport", "UniversityAPIProvider", "sync"]
