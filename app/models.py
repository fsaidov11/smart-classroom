"""Database tables for the Smart Attendance MVP.

Biometric data (FaceEmbedding) lives in its own table so it can be moved to a
separately protected schema/database later and erased per student on request.
"""
import enum
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SessionStatus(str, enum.Enum):
    scheduled = "scheduled"  # created, attendance not started
    running = "running"  # camera recognition window open
    reviewing = "reviewing"  # window closed, teacher reviewing results
    finalized = "finalized"  # teacher locked the attendance list


class AttendanceStatus(str, enum.Enum):
    present = "present"
    absent = "absent"  # only ever set by a teacher or by explicit finalization
    excused = "excused"


class AttendanceMethod(str, enum.Enum):
    auto = "auto"  # face recognition above the accept threshold
    review = "review"  # teacher confirmed an uncertain match
    manual = "manual"  # teacher set it directly
    finalize = "finalize"  # set by the finalization policy


class ReviewStatus(str, enum.Enum):
    pending = "pending"
    confirmed = "confirmed"
    rejected = "rejected"
    superseded = "superseded"  # student was later recognized automatically


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(primary_key=True)
    student_number: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200))
    institution: Mapped[str | None] = mapped_column(String(200))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # Provider sync (manual today, university API later): the provider's own id for this
    # record, so a later sync updates it instead of creating a duplicate.
    data_source: Mapped[str] = mapped_column(String(30), default="manual")
    external_id: Mapped[str | None] = mapped_column(String(100), index=True)

    faces: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), index=True)
    vector: Mapped[bytes] = mapped_column(LargeBinary)  # float32, L2-normalised
    dim: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(100))
    det_score: Mapped[float] = mapped_column(Float)
    image_path: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # "photo" = reference photo; "camera_confirmed" = a classroom-camera face a teacher confirmed,
    # which teaches the system how this student looks from the classroom camera.
    origin: Mapped[str] = mapped_column(String(30), default="photo")
    face_px: Mapped[int | None] = mapped_column(Integer)
    quality_note: Mapped[str | None] = mapped_column(String(200))

    student: Mapped[Student] = relationship(back_populates="faces")


class Course(Base):
    __tablename__ = "courses"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(50), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    teacher_name: Mapped[str | None] = mapped_column(String(200))
    term: Mapped[str | None] = mapped_column(String(50))  # e.g. "Fall 2026"
    classroom_id: Mapped[int | None] = mapped_column(ForeignKey("classrooms.id", ondelete="SET NULL"))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    data_source: Mapped[str] = mapped_column(String(30), default="manual")
    external_id: Mapped[str | None] = mapped_column(String(100), index=True)
    faculty: Mapped[str | None] = mapped_column(String(120))  # for the weekly report, e.g. "Computer Science"
    year: Mapped[int | None] = mapped_column(Integer)  # 1 = freshman, 2 = second year ...
    group_name: Mapped[str | None] = mapped_column(String(60))  # e.g. "CS-101"


class AppSetting(Base):
    """Small key/value settings changed from the app, e.g. the main language of the reports."""
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(60), primary_key=True)
    value: Mapped[str] = mapped_column(String(500))


class Enrollment(Base):
    __tablename__ = "enrollments"
    __table_args__ = (UniqueConstraint("course_id", "student_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"), index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), index=True)
    data_source: Mapped[str] = mapped_column(String(30), default="manual")


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    # DSS channel reference, RTSP URL, webcam index such as "0", or a video file path.
    source: Mapped[str] = mapped_column(String(500))
    active: Mapped[bool] = mapped_column(Boolean, default=True)


class Classroom(Base):
    __tablename__ = "classrooms"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    # The camera the agents use. A classroom may exist without one (set up rooms before
    # cameras are installed); agents then refuse to start with a clear message.
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    code: Mapped[str | None] = mapped_column(String(50))
    building: Mapped[str | None] = mapped_column(String(200))
    active: Mapped[bool] = mapped_column(Boolean, default=True)

    camera: Mapped[Camera | None] = relationship()


class ClassSession(Base):
    __tablename__ = "class_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    course_id: Mapped[int] = mapped_column(ForeignKey("courses.id"), index=True)
    classroom_id: Mapped[int] = mapped_column(ForeignKey("classrooms.id"))
    title: Mapped[str | None] = mapped_column(String(200))
    teacher_name: Mapped[str | None] = mapped_column(String(200))  # who taught this class (picked at the start)
    scheduled_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Optional recorded video for this lesson instead of the classroom's live camera.
    video_path: Mapped[str | None] = mapped_column(String(500))
    # Clock time at the first frame of video_path (e.g. read from the recorder's on-screen clock),
    # so recognition times can be shown as times of day, not only offsets into the video.
    recording_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[SessionStatus] = mapped_column(Enum(SessionStatus), default=SessionStatus.scheduled)
    window_minutes: Mapped[int | None] = mapped_column(Integer)
    attendance_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attendance_ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finalized_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    frames_processed: Mapped[int] = mapped_column(Integer, default=0)
    faces_seen: Mapped[int] = mapped_column(Integer, default=0)
    faces_rejected_quality: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)

    course: Mapped[Course] = relationship()
    classroom: Mapped[Classroom] = relationship()


class AttendanceRecord(Base):
    __tablename__ = "attendance_records"
    # The database itself guarantees one record per student per session.
    __table_args__ = (UniqueConstraint("session_id", "student_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("class_sessions.id", ondelete="CASCADE"), index=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"))
    status: Mapped[AttendanceStatus] = mapped_column(Enum(AttendanceStatus))
    method: Mapped[AttendanceMethod] = mapped_column(Enum(AttendanceMethod))
    similarity: Mapped[float | None] = mapped_column(Float)
    recognized_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    video_time_s: Mapped[float | None] = mapped_column(Float)  # offset into the video / window
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    note: Mapped[str | None] = mapped_column(Text)


class RecognitionReview(Base):
    """An uncertain match that a teacher must confirm or reject."""

    __tablename__ = "recognition_reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("class_sessions.id", ondelete="CASCADE"), index=True)
    candidate_student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"))
    similarity: Mapped[float] = mapped_column(Float)
    second_similarity: Mapped[float | None] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(String(50))  # low_score | small_margin | duplicate_in_frame
    crop_path: Mapped[str | None] = mapped_column(String(500))
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary)  # track-mean embedding (float32)
    model_name: Mapped[str | None] = mapped_column(String(100))  # model that made the embedding
    video_time_s: Mapped[float | None] = mapped_column(Float)
    observations: Mapped[int | None] = mapped_column(Integer)  # frames in the face track
    status: Mapped[ReviewStatus] = mapped_column(Enum(ReviewStatus), default=ReviewStatus.pending)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AuditLog(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    action: Mapped[str] = mapped_column(String(100), index=True)
    entity: Mapped[str] = mapped_column(String(50))
    entity_id: Mapped[int | None] = mapped_column(Integer)
    detail: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ============================================================ shared: agent event log
class AgentEvent(Base):
    """Append-only, de-duplicated record of what each agent produced.

    `key` is an idempotency key (e.g. "attendance:present:session=4:student=12"), so a retried
    write can never create a second event. Other systems (e.g. the university portal) can poll
    GET /api/events?after_id=... instead of reading agent tables. A message broker (RabbitMQ)
    can replace polling later without changing the producers.
    """

    __tablename__ = "agent_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    agent: Mapped[str] = mapped_column(String(20), index=True)  # attendance | activity | exam
    type: Mapped[str] = mapped_column(String(50))
    key: Mapped[str] = mapped_column(String(200), unique=True)
    payload: Mapped[str] = mapped_column(Text)  # JSON
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ============================================================ agent 2: classroom activity
class RunStatus(str, enum.Enum):
    running = "running"
    finished = "finished"
    failed = "failed"


class ActivityRun(Base):
    __tablename__ = "activity_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("class_sessions.id", ondelete="CASCADE"), index=True)
    status: Mapped[RunStatus] = mapped_column(Enum(RunStatus), default=RunStatus.running)
    window_s: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    samples: Mapped[int] = mapped_column(Integer, default=0)
    pose_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    last_error: Mapped[str | None] = mapped_column(Text)
    episodes: Mapped[str | None] = mapped_column(Text)  # JSON list of event episodes with durations
    annotated_video_path: Mapped[str | None] = mapped_column(String(500))
    source: Mapped[str | None] = mapped_column(String(300))  # camera name or video file name
    ratings: Mapped[str | None] = mapped_column(Text)  # JSON: behaviour rating per student (general class)


class ActivityWindow(Base):
    """Classroom-level numbers for one time window. No per-student data by design."""

    __tablename__ = "activity_windows"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("activity_runs.id", ondelete="CASCADE"), index=True)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    data: Mapped[str] = mapped_column(Text)  # JSON WindowSummary


# ============================================================ agent 3: exam invigilator
class ExamStatus(str, enum.Enum):
    scheduled = "scheduled"
    monitoring = "monitoring"
    ended = "ended"


class AlertStatus(str, enum.Enum):
    pending = "pending"
    event_confirmed = "event_confirmed"  # the supervisor saw the event happen; NOT a misconduct finding
    false_positive = "false_positive"  # the model was wrong
    dismissed = "dismissed"  # real but not relevant (e.g. permitted calculator, invigilator walking)
    escalated = "escalated"  # handed to the institution's exam-misconduct procedure


class ExamSession(Base):
    __tablename__ = "exam_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    exam_code: Mapped[str] = mapped_column(String(50))
    course_id: Mapped[int | None] = mapped_column(ForeignKey("courses.id"))
    classroom_id: Mapped[int] = mapped_column(ForeignKey("classrooms.id"))
    title: Mapped[str | None] = mapped_column(String(200))
    supervisor_name: Mapped[str] = mapped_column(String(200))
    starts_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ends_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    duration_minutes: Mapped[int] = mapped_column(Integer, default=120)
    rules: Mapped[str] = mapped_column(Text)  # JSON ExamRules
    keep_evidence: Mapped[bool] = mapped_column(Boolean, default=True)
    evidence_retention_days: Mapped[int] = mapped_column(Integer, default=30)
    record_video: Mapped[bool] = mapped_column(Boolean, default=True)  # full camera recording
    status: Mapped[ExamStatus] = mapped_column(Enum(ExamStatus), default=ExamStatus.scheduled)
    monitoring_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    monitoring_ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    samples: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    video_path: Mapped[str | None] = mapped_column(String(500))  # recorded exam instead of the live camera
    recording_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    annotated_video_path: Mapped[str | None] = mapped_column(String(500))
    exam_begun_s: Mapped[float | None] = mapped_column(Float)  # end of check-in (monitoring time), None = no check-in yet

    classroom: Mapped[Classroom] = relationship()


class ExamAlert(Base):
    __tablename__ = "exam_alerts"

    id: Mapped[int] = mapped_column(primary_key=True)
    exam_id: Mapped[int] = mapped_column(ForeignKey("exam_sessions.id", ondelete="CASCADE"), index=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"))
    type: Mapped[str] = mapped_column(String(50))
    video_time_s: Mapped[float] = mapped_column(Float)  # seconds since monitoring started
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    confidence: Mapped[float] = mapped_column(Float)
    description: Mapped[str] = mapped_column(Text)
    evidence_path: Mapped[str | None] = mapped_column(String(500))
    status: Mapped[AlertStatus] = mapped_column(Enum(AlertStatus), default=AlertStatus.pending)
    reviewer: Mapped[str | None] = mapped_column(String(200))
    review_comment: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # --- proctoring (v0.4): who, what category, how serious, evidence clip ---
    student_id: Mapped[int | None] = mapped_column(ForeignKey("students.id", ondelete="SET NULL"), index=True)
    track_id: Mapped[int | None] = mapped_column(Integer)
    person_label: Mapped[str | None] = mapped_column(String(200))  # name, or "Unknown #3"
    category: Mapped[str | None] = mapped_column(String(30))  # device | gaze | presence | zone
    severity: Mapped[str | None] = mapped_column(String(10))  # info | watch | high
    weight: Mapped[float | None] = mapped_column(Float)
    duration_s: Mapped[float | None] = mapped_column(Float)
    clip_path: Mapped[str | None] = mapped_column(String(500))  # browser-playable mp4
    gif_path: Mapped[str | None] = mapped_column(String(500))


class ExamParticipant(Base):
    """One person seen during an exam: a recognised student or an anonymous 'Unknown #n'.

    Filled by the proctoring agent and kept after the run so the report can show a per-student
    summary (suspicion score, event counts, how the identity was decided).
    """
    __tablename__ = "exam_participants"
    __table_args__ = (UniqueConstraint("exam_id", "label", name="uq_exam_participant_label"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    exam_id: Mapped[int] = mapped_column(ForeignKey("exam_sessions.id", ondelete="CASCADE"), index=True)
    student_id: Mapped[int | None] = mapped_column(ForeignKey("students.id", ondelete="SET NULL"))
    label: Mapped[str] = mapped_column(String(200))
    identity_source: Mapped[str] = mapped_column(String(20), default="none")  # face | seat | manual | none
    identity_score: Mapped[float | None] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float, default=0.0)  # final suspicion score 0-100
    level: Mapped[str] = mapped_column(String(10), default="ok")  # ok | watch | review
    events: Mapped[int] = mapped_column(Integer, default=0)
    first_seen_s: Mapped[float | None] = mapped_column(Float)
    last_seen_s: Mapped[float | None] = mapped_column(Float)
    face_path: Mapped[str | None] = mapped_column(String(500))


class Member(Base):
    """A person with their own access key (mentor, teacher or admin). Only a SHA-256 of the key is stored."""
    __tablename__ = "members"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(20))  # admin | supervisor | teacher
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    key_hint: Mapped[str] = mapped_column(String(8))  # last 4 characters, to tell keys apart
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ScheduleItem(Base):
    """An exam or a general class that starts by itself in a room at a set time (once, or on set weekdays)."""
    __tablename__ = "schedule_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    classroom_id: Mapped[int] = mapped_column(ForeignKey("classrooms.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(10))  # exam | class
    title: Mapped[str] = mapped_column(String(120))
    course_id: Mapped[int | None] = mapped_column(Integer)
    mentor: Mapped[str] = mapped_column(String(200), default="Mentor")
    start_local: Mapped[datetime] = mapped_column(DateTime)  # first (or only) start, local time of the server
    minutes: Mapped[int] = mapped_column(Integer, default=90)
    weekdays: Mapped[str] = mapped_column(String(20), default="")  # "" = once; "0,2" = every Monday and Wednesday
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_run_date: Mapped[str | None] = mapped_column(String(10))  # yyyy-mm-dd of the last start
    last_result: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LessonNotes(Base):
    """Transcript and notes made from a lesson's sound (app/agents/activity/notes.py)."""
    __tablename__ = "lesson_notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("class_sessions.id", ondelete="CASCADE"), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued | transcribing | writing notes | done | failed
    language: Mapped[str] = mapped_column(String(8), default="auto")  # asked for
    detected_language: Mapped[str | None] = mapped_column(String(8))
    engine: Mapped[str | None] = mapped_column(String(40))  # claude-opus-5-5 | offline | none
    transcript: Mapped[str | None] = mapped_column(Text)  # JSON [{start, end, text}]
    stats: Mapped[str | None] = mapped_column(Text)  # JSON speech minutes etc.
    notes: Mapped[str | None] = mapped_column(Text)  # JSON summary, key ideas, notes, questions, homework, topics
    error: Mapped[str | None] = mapped_column(String(500))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
