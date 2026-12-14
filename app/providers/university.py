from __future__ import annotations

from app.providers.base import CourseRecord, EnrollmentRecord, ProviderNotConfigured, StudentRecord


class UniversityAPIProvider:
    """Placeholder for the university information system.

    The university's API (URLs, authentication, field names) has not been provided, so no
    endpoints are invented here. To integrate: implement the three methods below with the real
    client, mapping each upstream record to StudentRecord / CourseRecord / EnrollmentRecord with
    the university's stable id as external_id, then run `app.providers.sync(db, provider)`.
    Until then every method raises ProviderNotConfigured and the platform keeps working on
    manually managed data.
    """

    name = "university"

    def __init__(self, base_url: str | None = None, token: str | None = None) -> None:
        self.base_url, self.token = base_url, token

    def _not_configured(self):
        raise ProviderNotConfigured("the university API provider is not implemented/configured yet; "
                                    "students and courses are managed manually")

    def students(self) -> list[StudentRecord]:
        self._not_configured()

    def courses(self) -> list[CourseRecord]:
        self._not_configured()

    def enrollments(self) -> list[EnrollmentRecord]:
        self._not_configured()
