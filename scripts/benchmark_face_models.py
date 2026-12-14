# Usage: python scripts/benchmark_face_models.py Photos results.json dlib buffalo_l buffalo_l@1280
# (dlib needs the original project's face_recognition install; the InsightFace packs download automatically)
"""Compare dlib (face_recognition, the current model) with InsightFace ArcFace models on the
user's portal photos, under simulated classroom conditions.

Gallery  = one clean portal photo per student (as enrolled today).
Probe    = 1080p synthetic "classroom frame": every student's face pasted on a grid at a given
           face width, with random tilt, brightness/contrast, blur, noise and JPEG compression.
           Second portal photos (two students) are used as probes too -> real genuine pairs.

LIMITATION: probes are derived from the same photo as the gallery (except the two second photos),
so absolute accuracy is optimistic. The comparison between models is still fair: same frames,
same gallery, each model with its own deployed decision rule.
"""
import itertools
import json
import re
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
PHOTOS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
FACE_WIDTHS = [90, 60, 45, 36, 28, 22]
SEEDS = [0, 1, 2]
SUFFIX = re.compile(r"(?:\s+new|\s*\(\d+\)|\s*-?\s*copy)+$", re.I)


def load(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


photos = sorted(p for p in PHOTOS.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
names = [" ".join(SUFFIX.sub("", p.stem).split()) for p in photos]
is_extra = [bool(SUFFIX.search(p.stem)) for p in photos]
students = sorted(set(names))
gallery_photos = {n: photos[i] for i, n in enumerate(names) if not is_extra[i]}
print(f"{len(photos)} photos, {len(students)} students", flush=True)


# ---------------------------------------------------------------- engines
class Dlib:
    name = "dlib (current)"

    def __init__(self):
        import face_recognition as fr
        self.fr = fr

    def faces(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        locs = self.fr.face_locations(rgb)  # HOG, upsample 1: what the app uses live
        encs = self.fr.face_encodings(rgb, locs)
        return [((l, t, r, b), e) for (t, r, b, l), e in zip(locs, encs)]

    def score(self, a, b):  # higher = more similar (negated distance)
        return -float(np.linalg.norm(a - b))

    def decide(self, ranked):  # app rule: distance <= 0.5 and margin >= 0.08
        (sid, s1), s2 = ranked[0], (ranked[1][1] if len(ranked) > 1 else -9)
        return sid if -s1 <= 0.5 and (s1 - s2) >= 0.08 else None


class Insight:
    def __init__(self, pack, det_size, label):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name=pack, allowed_modules=["detection", "recognition"],
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.5)
        self.det_size = det_size
        self.name = label

    def faces(self, bgr):
        # Adaptive detector input: close-up photos at 640, large camera frames at the configured size.
        from insightface.app.common import Face
        size = self.det_size if max(bgr.shape[:2]) > 1000 else (640, 640)
        det = self.app.det_model
        bboxes, kpss = det.detect(bgr, input_size=size)
        rec = self.app.models["recognition"]
        out = []
        for i in range(bboxes.shape[0]):
            f = Face(bbox=bboxes[i, :4], kps=kpss[i], det_score=bboxes[i, 4])
            rec.get(bgr, f)
            out.append((tuple(int(v) for v in f.bbox), f.normed_embedding))
        return out

    def score(self, a, b):
        return float(a @ b)

    def decide(self, ranked):  # platform rule: cos >= 0.45 and margin >= 0.05
        (sid, s1), s2 = ranked[0], (ranked[1][1] if len(ranked) > 1 else -9)
        return sid if s1 >= 0.45 and (s1 - s2) >= 0.05 else None


# ---------------------------------------------------------------- frames
def face_box_in_photo(engine_for_crop, img):
    """Ground-truth face width in the portal photo (use a strong detector once)."""
    fs = engine_for_crop.faces(img)
    return max(fs, key=lambda f: (f[0][2] - f[0][0]))[0]


def degrade(img, rng):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    alpha, beta = rng.uniform(0.6, 1.2), rng.uniform(-40, 25)  # contrast, brightness (dim rooms)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return img


def make_frame(face_width, seed, ref_boxes):
    rng = np.random.default_rng(seed * 1000 + face_width)
    canvas = np.full((1080, 1920, 3), 90, np.uint8)
    canvas[:] = rng.integers(60, 140, 3)
    truth = []
    cols = 6
    for k, p in enumerate(photos):
        img = degrade(load(p), rng)
        x1, y1, x2, y2 = ref_boxes[k]
        s = face_width / max(1, (x2 - x1))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cx, cy = 160 + (k % cols) * 300, 140 + (k // cols) * 260
        hh, ww = small.shape[:2]
        x0, y0 = int(cx - ww / 2), int(cy - hh / 2)
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(1920, x0 + ww), min(1080, y0 + hh)
        canvas[Y0:Y1, X0:X1] = small[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        fx1, fy1 = x0 + x1 * s, y0 + y1 * s
        truth.append((names[k], is_extra[k], (fx1, fy1, fx1 + (x2 - x1) * s, fy1 + (y2 - y1) * s)))
    # camera softness + sensor noise + compression
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.6 + 0.3 * rng.random())
    canvas = np.clip(canvas + rng.normal(0, 4, canvas.shape), 0, 255).astype(np.uint8)
    canvas = cv2.imdecode(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 1)
    return canvas, truth


def iou_center_hit(det, gt):
    cx, cy = (det[0] + det[2]) / 2, (det[1] + det[3]) / 2
    return gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]


# ---------------------------------------------------------------- run
def evaluate(engine, ref_boxes):
    t0 = time.time()
    gal = {}
    for n, p in gallery_photos.items():
        fs = engine.faces(load(p))
        if fs:
            gal[n] = max(fs, key=lambda f: f[0][2] - f[0][0])[1]
    # impostor separation between different students' portal photos
    imp = [engine.score(gal[a], gal[b]) for a, b in itertools.combinations(sorted(gal), 2)]
    res = {"engine": engine.name, "gallery_enrolled": len(gal), "students": len(students),
           "impostor_portal": {"closest": max(imp), "median": float(np.median(imp))}, "by_width": {}}

    for fw in FACE_WIDTHS:
        c = dict(faces=0, detected=0, correct=0, wrong=0, unsure=0, top1=0, extra_correct=0, extra_total=0)
        for seed in SEEDS:
            frame, truth = make_frame(fw, seed, ref_boxes)
            dets = engine.faces(frame)
            for name, extra, box in truth:
                c["faces"] += 1
                c["extra_total"] += extra
                hit = next((d for d in dets if iou_center_hit(d[0], box)), None)
                if hit is None:
                    continue
                c["detected"] += 1
                ranked = sorted(((n, engine.score(e, hit[1])) for n, e in gal.items()), key=lambda x: -x[1])
                c["top1"] += ranked[0][0] == name
                d = engine.decide(ranked)
                if d is None:
                    c["unsure"] += 1
                elif d == name:
                    c["correct"] += 1
                    c["extra_correct"] += extra
                else:
                    c["wrong"] += 1
        res["by_width"][fw] = c
        print(f"  {engine.name:32s} face {fw:3d}px: detected {c['detected']}/{c['faces']}  "
              f"auto-correct {c['correct']}  WRONG {c['wrong']}  unsure {c['unsure']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    which = sys.argv[3:] or ["dlib", "buffalo_l", "buffalo_l@1280", "antelopev2@1280"]
    ref_engine = Insight("buffalo_l", (640, 640), "ref")
    ref_boxes = [face_box_in_photo(ref_engine, load(p)) for p in photos]
    results = []
    for w in which:
        if w == "dlib":
            eng = Dlib()
        else:
            pack, _, size = w.partition("@")
            size = int(size or 640)
            eng = Insight(pack, (size, size), f"{pack} det {size}")
        print(f"\n== {eng.name}", flush=True)
        r = evaluate(eng, ref_boxes)
        print(f"   portal impostor closest: {r['impostor_portal']['closest']:.3f} median {r['impostor_portal']['median']:.3f}; {r['seconds']}s")
        results.append(r)
    OUT.write_text(json.dumps(results, indent=1))
