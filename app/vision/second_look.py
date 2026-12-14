"""Second look at a suspicious student's desk and hands with OWLv2 (Google, Apache-2.0).

The COCO detector does not know a phone lying flat on a desk or a laptop under a bowed head (exam 30, room 404:
a 30x15 px phone with a dark screen, nothing at any zoom). OWLv2 finds objects from text ("a mobile phone") and
was trained on far more varied pictures. It is too slow to run on every student every picture, so it runs only
for students whose behaviour is already suspicious (head bowed and still, hands hidden, a weak phone sighting),
in a background thread: the main loop never waits for it, the answer is attached at a later picture.

Optional: needs torch + transformers and the model folder (settings.owl_model_dir). Without them it is off.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

PROMPTS = ["a mobile phone", "a smartphone", "a pen", "a computer mouse", "a laptop", "a keyboard", "a sheet of paper"]
PHONE_PROMPTS = (0, 1)


class SecondLook:
    def __init__(self, model_dir: Path, threshold: float = 0.3, min_gap_s: float = 8.0) -> None:
        self.model_dir = Path(model_dir)
        self.threshold = threshold
        self.min_gap_s = min_gap_s  # per student
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._results: list[tuple[int, float, tuple[float, float, float, float], float]] = []  # tid, score, box, t
        self._lock = threading.Lock()
        self._last: dict[int, float] = {}
        self._model = None
        self._ok = None
        self.busy_ms: list[float] = []

    # ------------------------------------------------------------------ model
    def _load(self) -> bool:
        if self._ok is not None:
            return self._ok
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            if not (self.model_dir / "model.safetensors").exists():
                raise FileNotFoundError(self.model_dir / "model.safetensors")
            dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            self._proc = Owlv2Processor.from_pretrained(str(self.model_dir))
            self._model = Owlv2ForObjectDetection.from_pretrained(str(self.model_dir)).to(dev).eval()
            self._torch, self._dev = torch, dev
            self._ok = True
            threading.Thread(target=self._worker, name="second-look", daemon=True).start()
            log.info("Second look (OWLv2) ready on %s", dev)
        except Exception as exc:  # optional feature
            log.info("Second look (OWLv2) off: %s", exc)
            self._ok = False
        return self._ok

    @property
    def available(self) -> bool:
        return self._load()

    def detect(self, crop_bgr: np.ndarray) -> list[tuple[float, int, tuple[float, float, float, float]]]:
        """(score, prompt index, box in crop pixels) for every confident object, best first."""
        if not self._load():
            return []
        import cv2
        from PIL import Image
        torch = self._torch
        im = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        inp = self._proc(text=[PROMPTS], images=im, return_tensors="pt").to(self._dev)
        with torch.no_grad():
            out = self._model(**inp)
        side = float(max(im.size))  # OWLv2 pads the picture to a square
        logits = out.logits[0].sigmoid().float().cpu().numpy()
        boxes = out.pred_boxes[0].float().cpu().numpy() * side
        res = []
        for i in np.where(logits.max(axis=1) >= 0.1)[0]:
            j = int(logits[i].argmax())
            cx, cy, w, h = boxes[i]
            res.append((float(logits[i, j]), j, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
        res.sort(key=lambda r: -r[0])
        keep = []
        for r in res:
            if all(not (r[1] == k[1] and _iou(r[2], k[2]) > 0.3) for k in keep):
                keep.append(r)
        return keep

    # ------------------------------------------------------------------ background use
    def want(self, tid: int, t: float) -> bool:
        return self._ok is not False and t - self._last.get(tid, -1e9) >= self.min_gap_s and not self._q.full()

    def submit(self, tid: int, crop_bgr: np.ndarray, offset: tuple[int, int], hands: list[tuple[float, float]], t: float) -> None:
        """Queue a desk-and-hands crop of one student; drops it when the worker is busy."""
        if not self._load():
            return
        self._last[tid] = t
        try:
            self._q.put_nowait((tid, crop_bgr.copy(), offset, hands, t))
        except queue.Full:
            pass

    def take(self) -> list[tuple[int, float, tuple[float, float, float, float], float]]:
        """Phones found since the last call: (track, score, box in frame pixels, sample time)."""
        with self._lock:
            out, self._results = self._results, []
        return out

    def _worker(self) -> None:
        while True:
            tid, crop, (ox, oy), hands, t = self._q.get()
            t0 = time.perf_counter()
            try:
                hits = self.detect(crop)
            except Exception:  # never take the exam down
                log.exception("second look failed")
                continue
            self.busy_ms = (self.busy_ms + [(time.perf_counter() - t0) * 1000])[-50:]
            for score, j, b in hits:
                if j not in PHONE_PROMPTS or score < self.threshold:
                    continue
                bw, bh = b[2] - b[0], b[3] - b[1]
                if max(bw, bh) < 12 or max(bw, bh) > 0.6 * max(crop.shape[:2]):
                    continue  # specks and whole-desk boxes are not phones
                # a pen or a mouse that also scores as 'phone' usually scores higher as itself
                if any(k != j and k not in PHONE_PROMPTS and s2 >= score and _iou(b, b2) > 0.5 for s2, k, b2 in hits):
                    continue
                box = (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy)
                with self._lock:
                    self._results.append((tid, score, box, t))
                break


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
