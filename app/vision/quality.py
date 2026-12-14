"""Face quality gate: reject faces that are too small, blurry or weakly detected.

Recognition on poor crops is the main source of wrong matches in classrooms,
so it is cheaper to skip a face and wait for a better frame.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from app.vision.engine import DetectedFace


@dataclass
class QualityResult:
    ok: bool
    reason: str | None
    face_px: int
    blur_var: float


def crop_face(frame: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.0) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    if pad:
        dx, dy = int((x2 - x1) * pad), int((y2 - y1) * pad)
        x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return frame[y1:y2, x1:x2]


def check_quality(
    frame: np.ndarray,
    face: DetectedFace,
    *,
    min_face_px: int,
    min_det_score: float,
    min_blur_var: float,
) -> QualityResult:
    x1, y1, x2, y2 = face.bbox
    face_px = int(min(x2 - x1, y2 - y1))
    if face_px < min_face_px:
        return QualityResult(False, "too_small", face_px, 0.0)
    if face.det_score < min_det_score:
        return QualityResult(False, "low_detection_score", face_px, 0.0)

    crop = crop_face(frame, face.bbox)
    if crop.size == 0:
        return QualityResult(False, "out_of_frame", face_px, 0.0)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_var < min_blur_var:
        return QualityResult(False, "blurry", face_px, blur_var)
    return QualityResult(True, None, face_px, blur_var)
