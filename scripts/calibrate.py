"""Choose recognition thresholds from YOUR classroom data instead of guessing.

Prepare two labelled folders with the same layout as enroll_folder.py:

    reference/<student_number>_<Name>/*.jpg   good enrollment photos
    classroom/<student_number>_<Name>/*.jpg   face crops or frames from the real
                                              classroom camera (one person each)

The script embeds everything with the real model, then for each classroom
image compares it with every student's references:
  genuine score  = similarity to the correct student
  impostor score = best similarity to anyone else

It prints the false-accept / false-reject rate at several thresholds so you can
pick SC_ACCEPT_THRESHOLD (target: false accepts ~0%) and SC_REVIEW_THRESHOLD
(catch most of the remaining genuine faces for teacher review).

Usage:  python scripts/calibrate.py reference classroom
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.vision.engine import get_face_engine  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def embed_folder(root: Path, engine) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        sid = d.name.split("_")[0]
        for img in sorted(p for p in d.iterdir() if p.suffix.lower() in EXT):
            frame = cv2.imread(str(img))
            faces = engine.detect(frame) if frame is not None else []
            if not faces:
                print(f"  no face: {img}")
                continue
            biggest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            out.setdefault(sid, []).append(biggest.embedding)
    return out


def main() -> None:
    ref_dir, cls_dir = map(Path, sys.argv[1:3])
    engine = get_face_engine()
    print(f"model: {engine.model_name}")
    refs, probes = embed_folder(ref_dir, engine), embed_folder(cls_dir, engine)

    genuine, impostor = [], []
    for sid, vecs in probes.items():
        for v in vecs:
            scores = {other: max(float(r @ v) for r in rv) for other, rv in refs.items()}
            if sid in scores:
                genuine.append(scores.pop(sid))
            if scores:
                impostor.append(max(scores.values()))
    g, i = np.array(genuine), np.array(impostor)
    print(f"\n{len(g)} genuine comparisons, {len(i)} impostor comparisons")
    if len(g):
        print(f"genuine  score: min {g.min():.2f}  median {np.median(g):.2f}")
    if len(i):
        print(f"impostor score: max {i.max():.2f}  median {np.median(i):.2f}")
    print("\nthreshold  false-accept  false-reject")
    for t in np.arange(0.20, 0.75, 0.05):
        fa = (i >= t).mean() * 100 if len(i) else 0
        fr = (g < t).mean() * 100 if len(g) else 0
        print(f"   {t:.2f}      {fa:5.1f}%       {fr:5.1f}%")
    print("\nPick an accept threshold just above the highest impostor score; set review a bit lower.")
    print("More students and more classroom images give more trustworthy numbers (aim for 30+ students).")


if __name__ == "__main__":
    main()
