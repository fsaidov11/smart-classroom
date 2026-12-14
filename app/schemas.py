from datetime import datetime, timezone
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from app.dahua import DSS_SOURCE_PREFIX, channel_source
from app.models import AttendanceStatus


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


def to_utc(v: datetime | None) -> datetime | None:
    """Store times as UTC. A time without an offset is taken as the server's local time (what a
    teacher reads off the recorder's clock); SQLite would otherwise drop the offset silently."""
    return v.astimezone(timezone.utc) if v is not None else None


class StudentIn(BaseModel):
    student_number: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=200)
    institution: str | None = None


class StudentPatch(BaseModel):
    student_number: str | None = Field(default=None, min_length=1, max_length=64)
    full_name: str | None = Field(default=None, min_length=1, max_length=200)
    institution: str | None = None
    active: bool | None = None


class StudentOut(ORM):
    id: int
    student_number: str
    full_name: str
    institution: str | None
    active: bool
    data_source: str = "manual"
    external_id: str | None = None


class FaceOut(ORM):
    id: int
    model_name: str
    det_score: float
    created_at: datetime
    origin: str = "photo"
    face_px: int | None = None
    quality_note: str | None = None


class CourseIn(BaseModel):
    code: str = Field(min_length=1, max_length=50)
    name: str = Field(min_length=1, max_length=200)
    teacher_name: str | None = None
    term: str | None = Field(default=None, max_length=50)
    classroom_id: int | None = None
    faculty: str | None = Field(default=None, max_length=120)
    year: int | None = Field(default=None, ge=1, le=6)
    group_name: str | None = Field(default=None, max_length=60)


class CoursePatch(BaseModel):
    code: str | None = Field(default=None, min_length=1, max_length=50)
    name: str | None = Field(default=None, min_length=1, max_length=200)
    teacher_name: str | None = None
    term: str | None = Field(default=None, max_length=50)
    classroom_id: int | None = None
    active: bool | None = None
    faculty: str | None = Field(default=None, max_length=120)
    year: int | None = Field(default=None, ge=1, le=6)
    group_name: str | None = Field(default=None, max_length=60)


class CourseOut(ORM):
    id: int
    code: str
    name: str
    teacher_name: str | None
    term: str | None = None
    classroom_id: int | None = None
    active: bool = True
    data_source: str = "manual"
    faculty: str | None = None
    year: int | None = None
    group_name: str | None = None
    external_id: str | None = None


class EnrollIn(BaseModel):
    student_ids: list[int] = Field(min_length=1)


def validate_camera_source(source: str) -> str:
    if source.strip().startswith(DSS_SOURCE_PREFIX):
        return channel_source(source.strip().removeprefix(DSS_SOURCE_PREFIX))
    return source


CameraSource = Annotated[str, Field(min_length=1, max_length=500), AfterValidator(validate_camera_source)]


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    source: CameraSource = Field(description="DSS channel (dss://channel-id), RTSP URL, webcam index, or video path")


class CameraPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    source: CameraSource | None = None
    active: bool | None = None


class CameraOut(BaseModel):
    id: int
    name: str
    source_masked: str
    active: bool


class ClassroomIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    camera_id: int | None = None
    code: str | None = Field(default=None, max_length=50)
    building: str | None = Field(default=None, max_length=200)


class ClassroomPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    camera_id: int | None = None
    code: str | None = Field(default=None, max_length=50)
    building: str | None = Field(default=None, max_length=200)
    active: bool | None = None


class ClassroomOut(ORM):
    id: int
    name: str
    camera_id: int | None
    code: str | None = None
    building: str | None = None
    active: bool = True


class SessionIn(BaseModel):
    utc_times = field_validator("scheduled_start", "recording_started_at")(lambda cls, v: to_utc(v))

    course_id: int
    classroom_id: int
    title: str | None = None
    scheduled_start: datetime | None = None
    video_path: str | None = Field(default=None, max_length=500,
                                   description="recorded video on the server to analyse instead of the live camera")
    recording_started_at: datetime | None = Field(
        default=None, description="clock time of the video's first frame (shown as recognition times)")


class SessionPatch(BaseModel):
    utc_times = field_validator("scheduled_start", "recording_started_at")(lambda cls, v: to_utc(v))

    title: str | None = None
    scheduled_start: datetime | None = None
    video_path: str | None = Field(default=None, max_length=500)
    recording_started_at: datetime | None = None


class SessionOut(ORM):
    id: int
    course_id: int
    classroom_id: int
    title: str | None
    scheduled_start: datetime | None
    status: str
    window_minutes: int | None
    attendance_started_at: datetime | None
    attendance_ended_at: datetime | None
    finalized_at: datetime | None
    video_path: str | None = None
    recording_started_at: datetime | None = None


class StartIn(BaseModel):
    window_minutes: int | None = Field(default=None, ge=1)


class ManualIn(BaseModel):
    status: AttendanceStatus
    note: str | None = Field(default=None, max_length=500)


class ReviewOut(BaseModel):
    id: int
    candidate_student_id: int
    candidate_name: str
    candidate_number: str
    similarity: float
    second_similarity: float | None
    reason: str
    has_crop: bool
    created_at: datetime
    video_time_s: float | None = None
    observations: int | None = None


class ResolveIn(BaseModel):
    confirm: bool
    note: str | None = Field(default=None, max_length=500)
    add_reference: bool = Field(default=False, description="also store this camera face as a reference for the student")


class ImportItemDecision(BaseModel):
    index: int
    action: str = Field(pattern="^(new|existing|skip)$")
    student_id: int | None = None  # for action=existing
    full_name: str | None = Field(default=None, max_length=200)  # for action=new (defaults to the proposed name)
    student_number: str | None = Field(default=None, max_length=64)


class ImportConfirmIn(BaseModel):
    decisions: list[ImportItemDecision] = Field(min_length=1)
    course_id: int | None = None


class FinalizeIn(BaseModel):
    mark_unrecognized_absent: bool = True
