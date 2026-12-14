"""Face detection, recognition embedding and head pose.

Model: InsightFace "buffalo_l" pack
  - SCRFD-10G face detector
  - ArcFace ResNet-50 (WebFace600K) recogniser, 512-d embeddings
  - 3D 68-point landmark model, used here only for head pose (pitch / yaw / roll)

Chosen over dlib (the original project's model) after a benchmark on the class's portal
photos (docs/model_benchmark.md): at 36 px faces dlib marked 30/69 correctly, buffalo_l 66/69;
neither made a wrong identification. antelopev2 (ResNet-100) was not better and is 3x slower.

Adaptive detector size: SCRFD is run at 640 px for close-up photos (enrollment) and at
`camera_det_size` (default 1280) for large camera frames. A 1080p frame squeezed to 640 makes
a 36 px face 12 px, below what the detector finds reliably; one size for both breaks one case.

LICENSE NOTE: InsightFace code is MIT; the pretrained buffalo_l weights are for non-commercial
research. A production deployment needs a license review or another model (see the spec).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.config import get_settings


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels
    det_score: float
    embedding: np.ndarray | None  # 1-D float32, L2-normalised; None when not requested
    landmarks: np.ndarray | None = field(default=None, repr=False)
    pose: tuple[float, float, float] | None = None  # pitch, yaw, roll in degrees; None if not requested
    lmk68: np.ndarray | None = field(default=None, repr=False)  # 68 x (x, y) face landmarks (with pose)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)


class FaceEngine(Protocol):
    model_name: str

    def detect(self, frame_bgr: np.ndarray, *, embed: bool = True, pose: bool = False) -> list[DetectedFace]:
        """Detect faces; optionally compute recognition embeddings and/or head pose.

        The activity and exam agents call this with embed=False: they never identify anyone.
        """
        ...


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def det_input_size(frame_shape: tuple[int, ...], camera_det_size: int) -> tuple[int, int]:
    """640 for photos, camera_det_size for big frames, never larger than the frame itself."""
    longest = max(frame_shape[:2])
    if longest <= 1000:
        return (640, 640)
    size = min(camera_det_size, int(np.ceil(longest / 32) * 32))
    return (size, size)


def face_providers(ctx_id: int) -> list[str]:
    """CUDA on an NVIDIA server, CoreML on a Mac (GPU + Neural Engine), else CPU.

    Measured on the M3 Pro with a 4 MP frame: face detection 310 -> 36 ms, recognition 44 -> 3 ms per face,
    head pose 21 -> 2 ms per face; embeddings match the CPU ones (cosine 0.9998), so enrolled photos still match.
    """
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:  # pragma: no cover
        return ["CPUExecutionProvider"]
    if ctx_id == -2:
        return ["CPUExecutionProvider"]
    for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider"):
        if p in avail:
            return [p, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class InsightFaceEngine:
    def __init__(self, model: str, camera_det_size: int, ctx_id: int, det_thresh: float = 0.5) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("insightface is not installed. Run: pip install -r requirements-ai.txt") from exc

        providers = face_providers(ctx_id)
        # insightface forces CPU when ctx_id < 0, so pass 0 whenever an accelerator is used
        ctx_id = 0 if providers[0] != "CPUExecutionProvider" else -1
        import os
        app = FaceAnalysis(name=model, root=os.environ.get("INSIGHTFACE_HOME", "~/.insightface"),
                           allowed_modules=["detection", "recognition", "landmark_3d_68"], providers=providers)
        app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=det_thresh)
        self._det = app.det_model
        self._rec = app.models["recognition"]
        self._lmk = app.models.get("landmark_3d_68")
        self._camera_det_size = camera_det_size
        self._lock = threading.Lock()  # SCRFD keeps per-call state (input size); serialise detection
        self.model_name = f"insightface/{model}"
        self.providers = providers

    def detect(self, frame_bgr: np.ndarray, *, embed: bool = True, pose: bool = False) -> list[DetectedFace]:
        from insightface.app.common import Face

        size = det_input_size(frame_bgr.shape, self._camera_det_size)
        with self._lock:
            bboxes, kpss = self._det.detect(frame_bgr, input_size=size)
        out = []
        for i in range(bboxes.shape[0]):
            f = Face(bbox=bboxes[i, :4], kps=kpss[i] if kpss is not None else None, det_score=float(bboxes[i, 4]))
            emb = None
            if embed:
                self._rec.get(frame_bgr, f)
                emb = l2_normalize(f.normed_embedding)
            head, lm = None, None
            if pose and self._lmk is not None:
                self._lmk.get(frame_bgr, f)
                if f.get("pose") is not None:
                    p = f.pose
                    head = (float(p[0]), float(p[1]), float(p[2]))
                if f.get("landmark_3d_68") is not None:
                    lm = np.asarray(f.landmark_3d_68)[:, :2].astype(np.float32)
            x1, y1, x2, y2 = (int(round(v)) for v in f.bbox)
            out.append(DetectedFace((x1, y1, x2, y2), float(f.det_score), emb, f.kps, head, lm))
        return out


_engine: FaceEngine | None = None
_engine_lock = threading.Lock()


def get_face_engine() -> FaceEngine:
    """Build the configured engine once per process (model loading takes seconds)."""
    global _engine
    with _engine_lock:
        if _engine is None:
            s = get_settings()
            if s.face_engine != "insightface":
                raise RuntimeError(f"Unknown face engine '{s.face_engine}'. Tests inject one with set_face_engine().")
            _engine = InsightFaceEngine(s.insightface_model, s.camera_det_size, s.insightface_ctx_id)
    return _engine


def set_face_engine(engine: FaceEngine | None) -> None:
    global _engine
    _engine = engine
