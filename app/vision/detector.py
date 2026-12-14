"""Object detection with YOLOX (Apache-2.0) through onnxruntime: people, phones, laptops, books.

Why YOLOX: permissive license (Ultralytics YOLO is AGPL-3.0), runs on CPU through the same
onnxruntime that InsightFace already uses, so no PyTorch install is needed.

Models (COCO-80, downloaded once into SC_MODEL_DIR):
  yolox_s.onnx  ~36 MB  fast, CPU friendly          (default)
  yolox_m.onnx  ~100 MB more accurate on small objects
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{name}.onnx"

# COCO class ids that matter for classrooms and exams
# tv = desktop monitor. mouse/remote/keyboard are detected so they can COMPETE with "phone": with only the
# classes above, a computer mouse had no better label than "cell_phone" and was flagged as a phone.
COCO = {0: "person", 62: "tv", 63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard", 67: "cell_phone", 73: "book"}


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


class ObjectDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...


def ensure_model(model_dir: Path, name: str) -> Path:
    path = model_dir / f"{name}.onnx"
    if not path.exists():
        model_dir.mkdir(parents=True, exist_ok=True)
        url = YOLOX_URL.format(name=name)
        log.info("downloading %s -> %s", url, path)
        tmp = None
        try:
            with urllib.request.urlopen(url, timeout=20) as response, tempfile.NamedTemporaryFile(
                dir=model_dir, prefix=f"{name}-", suffix=".part", delete=False
            ) as output:
                tmp = Path(output.name)
                shutil.copyfileobj(response, output, length=1024 * 1024)
                size = response.headers.get("Content-Length")
                if not output.tell() or (size and output.tell() != int(size)):
                    raise OSError(f"Incomplete download for {path.name}")
            tmp.replace(path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return path


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ovr <= iou]
    return keep


class YoloxDetector:
    def __init__(self, model_path: Path, input_size: int = 640, score_thr: float = 0.25,
                 class_thr: dict[str, float] | None = None, nms_iou: float = 0.45) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=ort.get_available_providers())
        self.input_name = self.session.get_inputs()[0].name
        self.size = input_size
        self.score_thr = score_thr
        # Phones are small and easy to confuse, but missing one is worse than a reviewable false alert
        # person 0.25: low-confidence people (partly hidden) feed the tracker's second matching
        # pass; on their own they never start a track (ByteTracker needs >= 0.5 for that).
        self.class_thr = {"person": 0.25, "cell_phone": 0.25, "laptop": 0.40, "book": 0.40, "tv": 0.40,
                          "mouse": 0.30, "remote": 0.30, "keyboard": 0.35, **(class_thr or {})}
        self.nms_iou = nms_iou
        # Students sitting close overlap a lot; a low IoU would merge two neighbours into one person.
        self.nms_iou_by_label = {"person": 0.6}
        self._grids, self._strides = self._make_grids(input_size)

    @staticmethod
    def _make_grids(size: int):
        grids, strides = [], []
        for s in (8, 16, 32):
            h = w = size // s
            xv, yv = np.meshgrid(np.arange(w), np.arange(h))
            grids.append(np.stack((xv, yv), 2).reshape(1, -1, 2))
            strides.append(np.full((1, h * w, 1), s))
        return np.concatenate(grids, 1).astype(np.float32), np.concatenate(strides, 1).astype(np.float32)

    def detect(self, frame_bgr: np.ndarray, *, check_phone_class: bool = False) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        padded = np.full((self.size, self.size, 3), 114, np.uint8)
        resized = cv2.resize(frame_bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)  # BGR, 0-255, no normalisation
        out = self.session.run(None, {self.input_name: blob})[0]  # (1, N, 85)

        out[..., :2] = (out[..., :2] + self._grids) * self._strides
        out[..., 2:4] = np.exp(out[..., 2:4]) * self._strides
        pred = out[0]
        cls_ids = np.array(list(COCO))
        scores = pred[:, 4:5] * pred[:, 5 + cls_ids]  # objectness * class prob, only classes we use
        best = scores.argmax(1)
        best_score = scores[np.arange(len(scores)), best]
        mask = best_score >= self.score_thr
        # A "phone" must be the best of ALL 80 COCO classes (not only of ours): otherwise mice, remotes,
        # wallets and dark corners of keyboards become phones. (check_phone_class kept for API compatibility.)
        mask &= (cls_ids[best] != 67) | (pred[:, 5:].argmax(axis=1) == 67)
        if not mask.any():
            return []
        p, best, best_score = pred[mask], best[mask], best_score[mask]
        boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                          p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1) / r

        dets: list[Detection] = []
        for k, cid in enumerate(cls_ids):
            label = COCO[int(cid)]
            m = (best == k) & (best_score >= self.class_thr.get(label, self.score_thr))
            if not m.any():
                continue
            b, s = boxes[m], best_score[m]
            for i in nms(b, s, getattr(self, "nms_iou_by_label", {}).get(label, self.nms_iou)):
                x1, y1, x2, y2 = b[i]
                dets.append(Detection(label, float(s[i]), (max(0.0, float(x1)), max(0.0, float(y1)),
                                                           min(float(w), float(x2)), min(float(h), float(y2)))))
        return dets


class TiledDetector:
    """Runs the detector on the full frame plus overlapping tiles, so small objects at the back
    of a large room (phones, distant people) are seen at a usable size. Costs ~1 + tiles x time."""

    def __init__(self, base: YoloxDetector, grid: tuple[int, int] = (2, 2), overlap: float = 0.2,
                 *, check_phone_class: bool = False) -> None:
        self.base = base
        self.grid = grid
        self.overlap = overlap
        self.check_phone_class = check_phone_class

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        dets = list(self.base.detect(frame_bgr, check_phone_class=self.check_phone_class))
        gx, gy = self.grid
        tw, th = w / gx, h / gy
        ox, oy = tw * self.overlap, th * self.overlap
        for i in range(gx):
            for j in range(gy):
                x0, y0 = int(max(0, i * tw - ox)), int(max(0, j * th - oy))
                x1, y1 = int(min(w, (i + 1) * tw + ox)), int(min(h, (j + 1) * th + oy))
                for d in self.base.detect(frame_bgr[y0:y1, x0:x1], check_phone_class=self.check_phone_class):
                    bx = (d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0)
                    dets.append(Detection(d.label, d.score, bx))
        merged: list[Detection] = []
        for label in {d.label for d in dets}:
            group = [d for d in dets if d.label == label]
            b = np.array([d.box for d in group], np.float32)
            s = np.array([d.score for d in group], np.float32)
            kept = [group[i] for i in nms(b, s, 0.6 if label == "person" else 0.5)]
            merged += _drop_contained(kept) if label == "person" else kept
        return merged


def _drop_contained(dets: list[Detection], frac: float = 0.9) -> list[Detection]:
    """A tile edge can cut a person into a partial box lying inside the full one: drop it.
    Two real neighbours almost never have one box 90 % inside the other."""
    out = []
    for d in sorted(dets, key=lambda d: -(d.box[2] - d.box[0]) * (d.box[3] - d.box[1])):
        a = (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])
        inside = False
        for k in out:
            ix = max(0.0, min(d.box[2], k.box[2]) - max(d.box[0], k.box[0]))
            iy = max(0.0, min(d.box[3], k.box[3]) - max(d.box[1], k.box[1]))
            if a > 0 and ix * iy / a >= frac and d.score <= k.score + 0.1:
                inside = True
                break
        if not inside:
            out.append(d)
    return out


class AutoTiledDetector:
    """Plain detection for normal frames, tiled detection for very large ones (4 MP+ CCTV),
    where people at the back are too small for a single 640 px pass."""

    def __init__(self, base: YoloxDetector, min_width: int = 2000) -> None:
        self.base = base
        self.tiled = TiledDetector(base)
        self.min_width = min_width

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if frame_bgr.shape[1] >= self.min_width:
            return self.tiled.detect(frame_bgr)
        return self.base.detect(frame_bgr)


def build_detector(base: YoloxDetector, tiles: str) -> ObjectDetector:
    t = str(tiles).strip().lower()
    if t in ("true", "1", "yes", "on"):
        return TiledDetector(base)
    if t in ("false", "0", "no", "off"):
        return base
    return AutoTiledDetector(base)
