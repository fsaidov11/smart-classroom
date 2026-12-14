"""Make a sheet for checking automatic attendance by eye: for every student marked present
automatically, the enrollment photo next to the camera face at the moment of recognition.

The system has no ground truth for who is who in a recording. Someone who knows the students
should look at this sheet and note any wrong pair; that is the accuracy measurement.

    python scripts/verification_sheet.py --db results/lecture1/experiment.db --video lecture1.dav --out check.jpg

The camera face is found again by decoding the frame at the recorded video time and taking the
face most similar to the student's references (so it is the face the system matched, or the
closest one in that frame).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    os.environ["SC_DATABASE_URL"] = f"sqlite:///{a.db.resolve().as_posix()}"
    sys.path.insert(0, str(ROOT))

    import cv2
    import numpy as np
    from sqlalchemy import select

    from app.db import new_session
    from app.models import AttendanceMethod, AttendanceRecord, FaceEmbedding, Student
    from app.vision.engine import get_face_engine
    from app.vision.quality import crop_face

    db = new_session()
    recs = list(db.scalars(select(AttendanceRecord).where(AttendanceRecord.method == AttendanceMethod.auto,
                                                         AttendanceRecord.video_time_s.is_not(None))
                           .order_by(AttendanceRecord.video_time_s)))
    if not recs:
        print("no automatic attendance with video times in this database")
        return 1
    engine = get_face_engine()
    cap = cv2.VideoCapture(a.video)
    tiles = []
    for r in recs:
        st = db.get(Student, r.student_id)
        refs = list(db.scalars(select(FaceEmbedding).where(FaceEmbedding.student_id == st.id)))
        gallery = [np.frombuffer(f.vector, np.float32) for f in refs]
        photo = next((cv2.imread(f.image_path) for f in refs if f.image_path and Path(f.image_path).exists()), None)
        cap.set(cv2.CAP_PROP_POS_MSEC, float(r.video_time_s) * 1000)
        ok, frame = cap.read()
        crop, sim = None, None
        if ok:
            faces = engine.detect(frame)
            if faces:
                best = max(faces, key=lambda f: max(float(f.embedding @ g) for g in gallery))
                sim = max(float(best.embedding @ g) for g in gallery)
                crop = crop_face(frame, best.bbox, pad=0.4)
        tile = np.full((230, 360, 3), 245, np.uint8)
        for img, x in ((photo, 0), (crop, 180)):
            if img is not None and img.size:
                tile[0:180, x:x + 180] = cv2.resize(img, (180, 180))
        cv2.putText(tile, st.full_name[:30], (6, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        info = f"t={int(r.video_time_s) // 60}:{int(r.video_time_s) % 60:02d}  track {r.similarity:.2f}"
        if sim is not None:
            info += f"  frame {sim:.2f}"
        cv2.putText(tile, info, (6, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
        tiles.append(tile)
        print(f"{st.full_name:35s} t={r.video_time_s:6.0f}s track={r.similarity:.3f} frame={sim if sim is None else round(sim, 3)}")
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    head = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, "left: enrollment photo   right: camera face at recognition  (check each pair)", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(a.out), np.vstack([head, *rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
