"""Application settings, loaded from environment variables or a .env file.

Every variable is prefixed with SC_, e.g. SC_DATABASE_URL, SC_ACCEPT_THRESHOLD.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="SC_", extra="ignore")

    # Dahua DSS V8.7 (configured locally, never in the repository)
    dss_base_url: str = ''
    dss_username: str = ''
    dss_password: str = ''
    dss_verify_tls: bool = True
    dss_ca_bundle: Path | None = None
    dss_cert_sha256: str = ''
    dss_stream_type: int = Field(default=1, ge=1, le=2)
    dss_media_host: str = ''
    dss_media_port: int | None = Field(default=None, ge=1, le=65535)

    # --- Storage -----------------------------------------------------------
    # SQLite for one PC; PostgreSQL for the shared platform, e.g.
    # SC_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/smart_classroom
    database_url: str = "sqlite:///./data/smart_classroom.db"
    data_dir: Path = Path("./data")
    model_dir: Path = Path("./models")

    # --- Access (one key per role; real user accounts are the next step) ----
    api_key: str = "change-me"  # administrator
    teacher_key: str | None = None
    supervisor_key: str | None = None

    # --- Face engine (attendance) -------------------------------------------
    face_engine: str = "insightface"  # "insightface", or injected fakes in tests
    insightface_model: str = "buffalo_l"
    camera_det_size: int = 1280  # detector input for camera frames; 640 is used for photos
    insightface_ctx_id: int = -1  # -1 = automatic (CUDA GPU, else Apple CoreML, else CPU); 0 = first GPU; -2 = CPU only

    # --- Recognition decision rule ------------------------------------------
    # Cosine similarity. Starting values from the portal-photo benchmark (closest pair of
    # different students: 0.30). Calibrate on real classroom footage: scripts/calibrate.py
    accept_threshold: float = 0.45
    review_threshold: float = 0.30
    min_margin: float = 0.05
    min_hits: int = 2

    # Video attendance matches whole face TRACKS (average of a face's embeddings over frames),
    # not single frames. Calibrated on the DII lecture recordings (docs/video_experiments.md):
    # impostor (second-best) scores reached 0.22 at most over 59 tracks.
    recognition_mode: str = "track"  # "track" or "frame" (v0.2 behaviour)
    track_accept_threshold: float = 0.40
    track_accept_margin: float = 0.20
    track_review_threshold: float = 0.28
    track_review_margin: float = 0.10
    track_min_observations: int = 3

    # --- Face quality gate -----------------------------------------------------
    min_face_px: int = 36  # benchmark: 96% correct at 36 px, 0 wrong; below that mostly "unsure"
    min_det_score: float = 0.60
    min_blur_var: float = 30.0

    # --- Attendance session ------------------------------------------------
    sample_interval_s: float = 1.0
    default_window_minutes: int = 10
    max_window_minutes: int = 60

    # --- Shared object detection / pose (activity + exam agents) -------------
    yolox_model: str = "yolox_s"  # or yolox_m (more accurate on small phones, ~3x slower)
    # Extra 2x2 tiled pass so seated people in large frames are found: "auto" = on for frames
    # wider than 2000 px (e.g. 4 MP CCTV: 22-26 people found instead of 12-15), "true", "false".
    detector_tiles: str = "auto"
    # Body keypoints for raised hands / standing: "movenet" (Apache-2.0, ONNX, downloaded into
    # SC_MODEL_DIR), "rtmlib" (RTMPose via the rtmlib package), or "none".
    pose_backend: str = "movenet"

    # --- Classroom activity agent ----------------------------------------------
    activity_sample_interval_s: float = 2.0
    activity_window_s: int = 60
    activity_max_minutes: int = 180
    facing_front_max_yaw: float = 30.0
    head_down_pitch_drop: float = 25.0  # degrees below the room's typical pitch
    min_consecutive_samples: int = 2  # an event must persist this many samples

    # --- Exam invigilator agent ----------------------------------------------
    exam_sample_interval_s: float = 1.0  # production: SC_EXAM_SAMPLE_INTERVAL_S=0.5 (2/s) for finer gaze timing
    exam_clip_pre_s: float = 6.0  # evidence clip: seconds before the event ...
    exam_clip_post_s: float = 5.0  # ... and after it
    exam_clip_max_width: int = 960
    exam_identity_accept: float = 0.45  # face-track match to the roster; see docs/proctoring.md
    exam_identity_margin: float = 0.12
    exam_identity_min_faces: int = 5
    exam_identity_min_px: int = 28
    exam_identity_embed: bool = True
    # Second look (OWLv2) at the desk and hands of students who already look suspicious; off when the model
    # folder or torch/transformers are missing. Score needed for a phone, and seconds between looks per student.
    # Load the vision models in the background when the server starts, so the first exam after a restart is
    # ready in about a second instead of ~9 s (measured on the Mac). Tests switch it off.
    preload_models: bool = True
    run_scheduler: bool = True  # start scheduled exams and classes on time
    # Lessons: record the camera's sound and make notes after the lesson (transcript on this computer; written
    # notes with Claude when a key is set here or an `ant auth login` sign-in exists, else offline notes)
    class_record_audio: bool = True
    class_auto_notes: bool = True
    anthropic_api_key: str = ''
    # Full exam recording (camera stream copied as it is, for review and future training), per exam switch.
    exam_record_video: bool = True
    exam_recording_keep_days: int = 90
    exam_recording_min_free_gb: float = 10.0
    exam_second_look: bool = True
    owl_model_dir: Path = Path("./models/owlv2")
    owl_threshold: float = 0.3
    exam_phone_scan: int = 4  # students per picture whose hands are zoomed on (2 zoom levels each, ~8 ms per pass on CoreML; 0 = off)
    # Browsers cannot send headers from EventSource / <img> / <video>; allow ?key= on the exam media routes.
    allow_query_key: bool = True
    open_access: bool = False  # LOCAL USE ONLY: no keys, everyone is administrator. Never on a network.
    exam_alert_cooldown_s: int = 60
    evidence_dir_name: str = "exam_evidence"

    # --- Privacy / retention -------------------------------------------------
    keep_enrollment_images: bool = True  # needed to re-embed if the model changes
    delete_review_crops_on_finalize: bool = True
    max_faces_per_student: int = 10
    default_evidence_retention_days: int = 30

    @property
    def private_dir(self) -> Path:
        return self.data_dir / "private"

    def role_for_key(self, key: str | None) -> str | None:
        import secrets

        if not key:
            return None
        for role, expected in (("admin", self.api_key), ("teacher", self.teacher_key),
                               ("supervisor", self.supervisor_key)):
            if expected and secrets.compare_digest(key, expected):
                return role
        return None


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.private_dir.mkdir(parents=True, exist_ok=True)
    return s
