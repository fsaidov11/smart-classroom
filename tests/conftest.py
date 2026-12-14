"""Test setup: isolated temp database, fake face engine, in-memory video frames.

The fake engine lets us test every attendance rule deterministically without
downloading models or using a camera. Real-model accuracy is a separate
question answered by scripts/calibrate.py on real classroom footage.
"""
import os
import tempfile
from collections import deque

_TMP = tempfile.mkdtemp(prefix="sc_test_")
os.environ["SC_DATABASE_URL"] = f"sqlite:///{_TMP}/test.db"
os.environ["SC_DATA_DIR"] = _TMP
os.environ["SC_API_KEY"] = "test-key"
os.environ["SC_OPEN_ACCESS"] = "false"  # a local .env may switch keys off; tests check them
os.environ["SC_EXAM_SAMPLE_INTERVAL_S"] = "1.0"
os.environ["SC_FACE_ENGINE"] = "fake"
os.environ["SC_MIN_HITS"] = "2"
os.environ["SC_RECOGNITION_MODE"] = "frame"  # v0.2 rule tests; track mode has its own tests
os.environ["SC_POSE_BACKEND"] = "none"
os.environ["SC_PRELOAD_MODELS"] = "false"  # no real models in tests
os.environ["SC_EXAM_RECORD_VIDEO"] = "false"  # recorder has its own test
os.environ["SC_RUN_SCHEDULER"] = "false"  # tests call tick() themselves
os.environ["SC_CLASS_RECORD_AUDIO"] = "false"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.vision.engine import DetectedFace, set_face_engine  # noqa: E402
from app.vision.sources import ListFrameSource  # noqa: E402

DIM = 64
NOISE_AXIS = DIM - 1  # orthogonal to every student vector


def student_vec(i: int) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    v[i] = 1.0
    return v


def probe(mix: dict[int, float]) -> np.ndarray:
    """Embedding with an exact cosine similarity to chosen students.

    probe({1: 0.8}) -> similarity 0.80 to student-vector 1, 0.0 to the rest.
    """
    v = np.zeros(DIM, np.float32)
    for i, a in mix.items():
        v[i] = a
    rest = 1.0 - float(np.sum(v**2))
    v[NOISE_AXIS] = np.sqrt(max(rest, 0.0))
    return v


def face(emb: np.ndarray, x: int = 100, size: int = 120, score: float = 0.95, pose=None) -> DetectedFace:
    return DetectedFace(bbox=(x, 100, x + size, 100 + size), det_score=score, embedding=emb, pose=pose)


class FakeEngine:
    model_name = "fake/v1"

    def __init__(self) -> None:
        self.script: deque[list[DetectedFace]] = deque()

    def queue(self, *frames: list[DetectedFace]) -> None:
        self.script.extend(frames)

    def detect(self, frame, *, embed=True, pose=False):
        return self.script.popleft() if self.script else []


def sharp_frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)


def jpeg_bytes() -> bytes:
    return cv2.imencode(".jpg", sharp_frame())[1].tobytes()


@pytest.fixture()
def engine():
    e = FakeEngine()
    set_face_engine(e)
    yield e
    set_face_engine(None)


@pytest.fixture()
def client(engine):
    from app.db import Base, get_engine
    from app.main import app

    Base.metadata.drop_all(get_engine())  # fresh database for every test
    with TestClient(app, headers={"X-API-Key": "test-key"}) as c:
        frames: list = []
        c.frames = frames  # tests append frames here before starting attendance
        c.app.state.runners.source_factory = lambda src, interval: ListFrameSource(list(frames))
        yield c


@pytest.fixture()
def classroom_setup(client, engine):
    """Course with 3 students; students 1-3 enrolled with faces on vector axes 1-3."""
    n = 1
    ids = []
    for i in (1, 2, 3):
        r = client.post("/api/students", json={"student_number": f"S{n}-{i}", "full_name": f"Student {n}-{i}"})
        assert r.status_code == 201, r.text
        sid = r.json()["id"]
        ids.append(sid)
        engine.queue([face(student_vec(i))])
        r = client.post(f"/api/students/{sid}/faces", files={"image": ("f.jpg", jpeg_bytes(), "image/jpeg")})
        assert r.status_code == 201, r.text
    axes = dict(zip(ids, (1, 2, 3)))
    course = client.post("/api/courses", json={"code": f"CS{n}", "name": "Computer Vision"}).json()
    client.post(f"/api/courses/{course['id']}/enrollments", json={"student_ids": ids})
    cam = client.post("/api/cameras", json={"name": f"cam{n}", "source": "rtsp://admin:secret@10.0.0.5:554/s1"}).json()
    room = client.post("/api/classrooms", json={"name": f"Room {n}", "camera_id": cam["id"]}).json()
    sess = client.post("/api/sessions", json={"course_id": course["id"], "classroom_id": room["id"]}).json()
    return {"students": ids, "axes": axes, "course": course, "camera": cam, "room": room, "session": sess}
