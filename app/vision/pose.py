"""Optional body-keypoint estimation for the "raised hand" and (experimental) "standing" indicators.

Backends (top-down: run on each person box from the YOLOX detector):
  movenet  Google MoveNet SinglePose Thunder (Apache-2.0), one ONNX file (~25 MB) downloaded
           into SC_MODEL_DIR on first use. Default; needs only onnxruntime.
  rtmlib   RTMPose-m (Apache-2.0) via the rtmlib package (downloads from OpenMMLab).
  none     raised hands / standing are reported as "not measured", never as zero.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

MOVENET_URL = ("https://raw.githubusercontent.com/Kazuhito00/MoveNet-Python-Example/main/onnx/"
               "movenet_singlepose_thunder_4.onnx")
L_HIP, R_HIP, L_KNEE, R_KNEE = 11, 12, 13, 14
RTMPOSE_M = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
             "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip")

# COCO-17 keypoint indices
NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10


class PoseEstimator(Protocol):
    def estimate(self, frame_bgr: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
        """One (17, 3) array [x, y, confidence] per box, in frame pixels."""
        ...


class RtmlibPose:
    def __init__(self, model: str = RTMPOSE_M, device: str = "cpu") -> None:
        try:
            from rtmlib import RTMPose
        except ImportError as exc:
            raise RuntimeError("SC_POSE_BACKEND=rtmlib needs: pip install rtmlib") from exc
        self._model = RTMPose(onnx_model=model, model_input_size=(192, 256), backend="onnxruntime", device=device)

    def estimate(self, frame_bgr, boxes):
        if not boxes:
            return []
        kpts, scores = self._model(frame_bgr, bboxes=[list(b) for b in boxes])
        return [np.concatenate([kpts[i], scores[i][:, None]], axis=1) for i in range(len(boxes))]


class MoveNetPose:
    """MoveNet Thunder on a square crop around each person (25% padding), 256x256 input."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self._s = ort.InferenceSession(str(model_path), providers=ort.get_available_providers())
        self._in = self._s.get_inputs()[0].name
        self._size = int(self._s.get_inputs()[0].shape[1])

    def estimate(self, frame_bgr, boxes):
        import cv2

        out = []
        H, W = frame_bgr.shape[:2]
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            side = int(max(x2 - x1, y2 - y1) * 1.25) or 1
            X1, Y1 = int(cx - side / 2), int(cy - side / 2)
            crop = np.zeros((side, side, 3), np.uint8)
            sx1, sy1, sx2, sy2 = max(0, X1), max(0, Y1), min(W, X1 + side), min(H, Y1 + side)
            if sx2 > sx1 and sy2 > sy1:
                crop[sy1 - Y1:sy2 - Y1, sx1 - X1:sx2 - X1] = frame_bgr[sy1:sy2, sx1:sx2]
            inp = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (self._size, self._size)).astype(np.int32)[None]
            k = self._s.run(None, {self._in: inp})[0][0, 0]  # 17 x (y, x, score), normalised to the crop
            out.append(np.stack([X1 + k[:, 1] * side, Y1 + k[:, 0] * side, k[:, 2]], 1))
        return out


def ensure_movenet(model_dir: Path) -> Path:
    path = Path(model_dir) / "movenet_singlepose_thunder_4.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s -> %s", MOVENET_URL, path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MOVENET_URL, tmp)
        tmp.rename(path)
    return path


def is_standing(kp: np.ndarray, min_conf: float = 0.3) -> bool | None:
    """EXPERIMENTAL. Standing if the thigh hangs roughly vertically below the hip; seated if the
    thigh is roughly level with the hip. Thigh drop is measured against torso length so it works
    at different distances. None when hips/knees are hidden (often by desks) or ambiguous."""
    sh = [kp[i] for i in (L_SHOULDER, R_SHOULDER) if kp[i, 2] >= min_conf]
    best = None
    for hip, knee in ((L_HIP, L_KNEE), (R_HIP, R_KNEE)):
        if kp[hip, 2] < min_conf or kp[knee, 2] < min_conf or not sh:
            continue
        torso = abs(kp[hip, 1] - min(p[1] for p in sh)) or 1.0
        drop = (kp[knee, 1] - kp[hip, 1]) / torso
        best = drop if best is None else max(best, drop)
    if best is None:
        return None
    if best >= 0.70:
        return True
    if best <= 0.40:
        return False
    return None


def hand_raised(kp: np.ndarray, min_conf: float = 0.3) -> bool | None:
    """True if a wrist is clearly above the head line, False if both arms are visibly down,
    None if the keypoints are too uncertain to say.

    'Above the head line' = higher than the eyes/nose by at least 30% of the shoulder width,
    with the elbow also above the shoulder (excludes a hand resting on the head/chin).
    """
    head_pts = [kp[i] for i in (NOSE, L_EYE, R_EYE) if kp[i, 2] >= min_conf]
    sh = [kp[i] for i in (L_SHOULDER, R_SHOULDER) if kp[i, 2] >= min_conf]
    if not head_pts or len(sh) < 2:
        return None
    head_y = min(p[1] for p in head_pts)
    shoulder_w = abs(sh[0][0] - sh[1][0]) or 1.0
    shoulder_y = min(p[1] for p in sh)
    seen_any_arm = False
    for wrist, elbow in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
        if kp[wrist, 2] < min_conf:
            continue
        seen_any_arm = True
        elbow_up = kp[elbow, 2] >= min_conf and kp[elbow, 1] < shoulder_y
        if kp[wrist, 1] < head_y - 0.3 * shoulder_w and elbow_up:
            return True
    return False if seen_any_arm else None


def build_pose_estimator(backend: str, model_dir: Path | None = None) -> PoseEstimator | None:
    if backend in ("", "none", None):
        return None
    if backend == "movenet":
        try:
            return MoveNetPose(ensure_movenet(model_dir or Path("./models")))
        except Exception as exc:
            log.error("MoveNet unavailable, raised hands / standing will be 'not measured': %s", exc)
            return None
    if backend == "rtmlib":
        try:
            return RtmlibPose()
        except Exception as exc:  # the rest of the agent still works without pose
            log.error("pose backend unavailable, raised hands will be 'not measured': %s", exc)
            return None
    raise ValueError(f"unknown pose backend {backend!r}")



# ---------------------------------------------------------------- exam postures (v0.4)
def _pt(kp, i, c=0.3):
    return (float(kp[i, 0]), float(kp[i, 1])) if kp[i, 2] >= c else None


def photo_pose(kp: np.ndarray) -> bool | None:
    """Both hands raised together in front of the chest/face: the posture of holding a phone to photograph a
    paper or a screen. Not a raised hand (one arm above the head), not hands at the head (scarf, glasses,
    rubbing eyes), not stretching (hands above the head). None = arms not visible enough to say."""
    ls, rs, nose = _pt(kp, L_SHOULDER), _pt(kp, R_SHOULDER), _pt(kp, NOSE, 0.2)
    lw, rw, le, re = _pt(kp, L_WRIST), _pt(kp, R_WRIST), _pt(kp, L_ELBOW, 0.2), _pt(kp, R_ELBOW, 0.2)
    if not (ls and rs and lw and rw and le and re):
        return None
    sw = max(8.0, abs(ls[0] - rs[0]), ((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2) ** 0.5)
    sh_y = (ls[1] + rs[1]) / 2
    wx, wy = (lw[0] + rw[0]) / 2, (lw[1] + rw[1]) / 2
    together = ((lw[0] - rw[0]) ** 2 + (lw[1] - rw[1]) ** 2) ** 0.5 <= 0.9 * sw
    raised = wy <= sh_y + 0.45 * sw          # at chest height or above
    not_above_head = nose is None or wy >= nose[1] - 0.35 * sw
    forearms_up = lw[1] < le[1] and rw[1] < re[1]
    in_front = min(ls[0], rs[0]) - 0.6 * sw <= wx <= max(ls[0], rs[0]) + 0.6 * sw
    at_head = nose is not None and abs(wx - nose[0]) < 0.35 * sw and abs(wy - nose[1]) < 0.45 * sw
    return bool(together and raised and not_above_head and forearms_up and in_front and not at_head)


def hands_hidden(kp: np.ndarray) -> bool | None:
    """Both wrists out of sight (under the desk) while the shoulders are clearly visible."""
    if kp[L_SHOULDER, 2] < 0.35 or kp[R_SHOULDER, 2] < 0.35:
        return None
    return bool(kp[L_WRIST, 2] < 0.15 and kp[R_WRIST, 2] < 0.15)


def wrists(kp: np.ndarray, c: float = 0.3) -> list[tuple[float, float]]:
    return [w for w in (_pt(kp, L_WRIST, c), _pt(kp, R_WRIST, c)) if w]


def head_bow(kp: np.ndarray) -> tuple[float, float, float, float] | None:
    """How high the head sits above the shoulder line, in shoulder widths (+0.4 upright from a high corner
    camera, below 0 when bowed onto the desk). Works when the face is hidden: the nose and eyes are still found
    by the body pose. Returns (bow, head_x, head_y, shoulder_width) or None."""
    if kp is None or kp[L_SHOULDER, 2] < 0.3 or kp[R_SHOULDER, 2] < 0.3:
        return None
    sw = float(np.hypot(*(kp[L_SHOULDER, :2] - kp[R_SHOULDER, :2])))
    head = [kp[i] for i in (0, 1, 2) if kp[i, 2] >= 0.2]  # nose, eyes
    if sw < 15 or not head:
        return None
    hx = float(np.mean([k[0] for k in head]))
    hy = float(np.mean([k[1] for k in head]))
    shy = float(kp[L_SHOULDER, 1] + kp[R_SHOULDER, 1]) / 2
    return (shy - hy) / sw, hx, hy, sw
