"""Run the proctoring engine over a recorded exam video, offline (no server, no database).

    python scripts/proctor_demo.py exam_demo.mp4 --out results/demo [--enroll-from-video]

Prints each event with its time, writes an annotated video, and one GIF per event.
--enroll-from-video names people by their best face in the first 20 s (test of identity logic only).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from app.agents.exam.rules import ExamRules
from app.proctor.clips import ClipRecorder
from app.proctor.engine import ProctorEngine
from app.proctor.identity import IdentityBook
from app.proctor.policy import ProctorPolicy
from app.vision import overlay
from app.vision.matcher import Gallery
from app.vision.observe import build_observer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="results/proctor_demo")
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--max-s", type=float, default=1e9)
    ap.add_argument("--expected", type=int, default=None)
    ap.add_argument("--enroll-from-video", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    obs_builder = build_observer(include_body_pose=True, hand_scan=True, embed=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = n_frames / fps
    rules = ExamRules(expected_people=a.expected)
    names, gallery = {}, None
    if a.enroll_from_video:  # test only: faces from the first 20 s become the "roster"
        probe = build_observer(include_body_pose=True, hand_scan=True, embed=True)
        from collections import defaultdict
        embs = defaultdict(list)
        t = 0.0
        while t < min(20, total):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, fr = cap.read()
            if not ok:
                break
            ob = probe.observe(fr, t)
            for p in ob.persons:
                if p.embedding is not None and p.face_box and (p.face_box[2] - p.face_box[0]) >= 28:
                    embs[p.track_id].append(p.embedding)
            t += 1.0
        gallery = Gallery({i + 100: v[:8] for i, (k, v) in enumerate(embs.items()) if len(v) >= 3})
        names = {sid: f"Student {i + 1}" for i, sid in enumerate(gallery.student_ids)}
        print("enrolled", len(gallery), "faces from video")
        obs_builder = build_observer(include_body_pose=True, hand_scan=True, embed=True)  # fresh tracker
    book = IdentityBook(gallery, names, accept=0.38, margin=0.12, min_faces=3, min_px=28)
    eng = ProctorEngine(rules, ProctorPolicy(), book)
    results = []
    rec = ClipRecorder(6, 5, 1 / a.step * 1.0, out / "clips", 960, lambda i, m, g: print("   clip", i, m, g))
    vw = None
    t = 0.0
    t0 = time.time()
    aid = 0
    while t < min(total, a.max_s):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            break
        ob = obs_builder.observe(fr, t)
        cands, closed = eng.update(ob, fr)
        rows = {r["track_id"]: r for r in eng.snapshot(ob)}
        items = []
        for p in ob.persons:
            r = rows.get(p.track_id, {})
            col = "red" if (p.phone or r.get("level") == "review") else "amber" if r.get("level") == "watch" else "green"
            yaw = f" y{p.yaw:+.0f}" if p.yaw is not None else ""
            items.append((p.box, f"{r.get('label', p.track_id)}{yaw} {r.get('score', 0):.0f}", col))
        items += [(ph.box, "phone", "red") for ph in ob.phones]
        img = overlay.draw_items(fr, items)
        cv2.putText(img, f"{t:5.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        rec.push(t, img)
        for c in cands:
            aid += 1
            eng.register(aid, c)
            rec.request(aid, c.t, f"alert_{aid}")
            print(f"[{t:6.1f}s] {c.type:16s} sev={c.severity} w={c.weight:>4} conf={c.confidence}  {c.description}")
            results.append((t, c))
        for k, d in closed:
            print(f"[{t:6.1f}s]   ended {k} after {d}s")
        if vw is None:
            h, w = img.shape[:2]
            vw = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1 / a.step * 2, (w, h))
        vw.write(img)
        t += a.step
    vw and vw.release()
    rec.flush()
    print(f"\n{len(results)} events in {total:.0f}s of video; processed in {time.time() - t0:.0f}s")
    for r in eng.snapshot(None):
        print("  ", r["label"], r["score"], r["level"])
    print("identities:", {k: (v.label(), v.source, round(v.score, 2)) for k, v in book.ids.items()})


if __name__ == "__main__":
    main()
