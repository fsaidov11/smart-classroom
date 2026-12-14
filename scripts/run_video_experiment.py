"""Run the platform's agents on a recorded video and save everything for inspection.

Uses the SAME code paths as the server (portal import, attendance runner, activity agent, exam
agent), with a fresh database in the output folder, so results reflect what the platform does.

Example:
    python scripts/run_video_experiment.py --video lecture2.dav --photos Photos --out results/lecture2 \\
        --agents attendance,activity --recording-start "2026-10-12 13:13:01+05:00" --window-minutes 10

Outputs (in --out):
    attendance.json / attendance.csv / attendance_annotated.mp4 / review_crops.jpg
    activity.json / activity_windows.csv / activity_annotated.mp4
    exam.json / exam_alerts.csv / exam_annotated.mp4 / evidence/
    summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--photos", help="folder of portal photos to enroll (needed for attendance)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--agents", default="attendance,activity")
    ap.add_argument("--course", default="EXP")
    ap.add_argument("--title", default="")
    ap.add_argument("--recording-start", help="clock time of the first frame, e.g. '2026-10-12 13:13:01+05:00'")
    ap.add_argument("--window-minutes", type=float, default=10)
    ap.add_argument("--activity-window-s", type=int, default=60)
    ap.add_argument("--exam-rules", default="{}", help="JSON exam rules")
    ap.add_argument("--no-video", action="store_true", help="skip annotated videos")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    os.environ["SC_DATABASE_URL"] = f"sqlite:///{(out / 'experiment.db').as_posix()}"
    os.environ["SC_DATA_DIR"] = str(out / "data")
    os.environ.setdefault("SC_MODEL_DIR", str(ROOT / "models"))
    sys.path.insert(0, str(ROOT))

    from app.config import get_settings
    from app.db import init_db, new_session
    from app.models import ClassSession, Classroom, Course
    from app.vision.annotate import AnnotatedVideoWriter

    init_db()
    s = get_settings()
    video = str(Path(a.video).resolve())
    start = datetime.fromisoformat(a.recording_start) if a.recording_start else None
    start_utc = start.astimezone(timezone.utc) if start else None  # what the database stores
    agents = [x.strip() for x in a.agents.split(",") if x.strip()]
    summary: dict = {"video": Path(video).name, "agents": agents, "started": datetime.now().isoformat(timespec="seconds")}

    db = new_session()
    room = Classroom(name="Experiment room")
    db.add(room)
    db.commit()
    room_id = room.id
    db.close()

    # ---------------------------------------------------------------- enrollment
    course_id = None
    if a.photos:
        from app.attendance.portal_import import import_folder

        rep = import_folder(Path(a.photos), a.course, a.course, None, dry_run=False)
        summary["enrollment"] = {"students": len(rep.created) + len(rep.linked), "photos": rep.photos_added,
                                 "problems": rep.problems, "warnings": rep.warnings}
        db = new_session()
        course_id = db.query(Course).filter_by(code=a.course).one().id
        db.close()

    # ---------------------------------------------------------------- attendance
    if "attendance" in agents:
        from app.attendance.runner import RunnerManager
        from app.attendance.service import pending_reviews, session_summary

        db = new_session()
        cs = ClassSession(course_id=course_id, classroom_id=room_id, title=a.title or Path(video).stem,
                          video_path=video, recording_started_at=start_utc)
        db.add(cs)
        db.commit()
        sid = cs.id
        db.close()
        mgr = RunnerManager()
        writer = None if a.no_video else AnnotatedVideoWriter(out / "attendance_annotated.mp4", 1 / s.sample_interval_s,
                                                               title="Attendance", clock_start=start)

        def hook(runner):
            def on_frame(frame, rep):
                if writer:
                    present = len(runner.processor._present)
                    writer.write(frame, rep.t, rep.overlay, f"faces {rep.faces}  present {present}")
                if int(rep.t) % 60 == 0:
                    print(f"  attendance t={rep.t:6.0f}s faces={rep.faces} present={len(runner.processor._present)}", flush=True)
            runner.on_frame = on_frame
            hook.runner = runner

        mgr.on_start = hook
        t0 = time.time()
        mgr.start(sid, a.window_minutes)
        mgr.wait(sid)
        if writer:
            writer.close()
        db = new_session()
        summ = session_summary(db, db.get(ClassSession, sid))
        reviews = pending_reviews(db, sid)
        names = {r["student_id"]: r["full_name"] for r in summ["students"]}
        rev = [{"id": r.id, "candidate": names.get(r.candidate_student_id), "similarity": r.similarity,
                "second": r.second_similarity, "reason": r.reason, "observations": r.observations,
                "video_time_s": r.video_time_s, "crop": r.crop_path} for r in reviews]
        db.close()
        summ["reviews"] = rev
        summ["track_stats"] = hook.runner.processor.stats
        summ["processing_seconds"] = round(time.time() - t0, 1)
        (out / "attendance.json").write_text(json.dumps(summ, indent=1, default=str))
        with open(out / "attendance.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["student_number", "full_name", "state", "verification", "first_recognized_video_s",
                        "first_recognized_clock", "similarity"])
            for r in summ["students"]:
                w.writerow([r["student_number"], r["full_name"], r["state"], r["verification"] or "",
                            r["video_time_s"] if r["video_time_s"] is not None else "", r["recognized_at"] or "",
                            r["similarity"] if r["similarity"] is not None else ""])
        _review_sheet(rev, out / "review_crops.jpg")
        summary["attendance"] = {"counts": summ["counts"], "track_stats": summ["track_stats"],
                                 "frames": summ["pipeline"]["frames_processed"],
                                 "faces_seen": summ["pipeline"]["faces_seen"],
                                 "processing_seconds": summ["processing_seconds"]}
        print("attendance:", summary["attendance"], flush=True)

    # ---------------------------------------------------------------- activity
    if "activity" in agents:
        from app.agents.activity.service import ActivityAgent, activity_report
        from app.agents.base import LoopRegistry
        from app.vision.observe import build_observer
        from app.vision.sources import open_frame_source

        db = new_session()
        cs = ClassSession(course_id=course_id or _dummy_course(db), classroom_id=room_id, title="activity",
                          video_path=video, recording_started_at=start_utc)
        db.add(cs)
        db.commit()
        sid = cs.id
        db.close()
        agent = ActivityAgent(LoopRegistry(), open_frame_source, build_observer)
        t0 = time.time()
        run_id = agent.start(sid, minutes=10_000, window_s=a.activity_window_s,
                             annotated_video=not a.no_video)
        agent.registry.wait(("activity", sid))
        db = new_session()
        rep = activity_report(db, sid, False)
        db.close()
        rep["processing_seconds"] = round(time.time() - t0, 1)
        (out / "activity.json").write_text(json.dumps(rep, indent=1, default=str))
        run = rep["runs"][0]
        if run.get("video_path") and Path(run["video_path"]).exists():
            shutil.copy(run["video_path"], out / "activity_annotated.mp4")
        with open(out / "activity_windows.csv", "w", newline="", encoding="utf-8-sig") as fh:
            keys = ["start_s", "end_s", "samples", "people_median", "faces_visible_share", "facing_front_share",
                    "head_down_share", "phone_events", "hand_raise_events", "standing_people", "moving_people",
                    "entries", "exits", "visibility"]
            w = csv.writer(fh)
            w.writerow(keys)
            for win in run["windows"]:
                w.writerow([win.get(k) for k in keys])
        summary["activity"] = {"summary": run["summary"], "samples": run["samples"], "status": run["status"],
                               "error": run["last_error"], "processing_seconds": rep["processing_seconds"]}
        print("activity:", summary["activity"], flush=True)

    # ---------------------------------------------------------------- exam
    if "exam" in agents:
        from app.agents.base import LoopRegistry
        from app.agents.exam.rules import ExamRules
        from app.agents.exam.service import ExamAgent, exam_report
        from app.models import ExamAlert, ExamSession
        from app.vision.observe import build_observer
        from app.vision.sources import open_frame_source

        rules = ExamRules.from_dict(json.loads(a.exam_rules))
        db = new_session()
        ex = ExamSession(exam_code="EXP-EXAM", classroom_id=room_id, supervisor_name="experiment", duration_minutes=480,
                         rules=json.dumps(rules.as_dict()), video_path=video, recording_started_at=start_utc)
        db.add(ex)
        db.commit()
        eid = ex.id
        db.close()
        agent = ExamAgent(LoopRegistry(), open_frame_source, partial(build_observer, include_body_pose=False),
                          detail_observer_factory=partial(build_observer, include_body_pose=False, phone_detail=True))
        t0 = time.time()
        agent.start(eid, annotated_video=not a.no_video)
        agent.registry.wait(("exam", eid))
        db = new_session()
        ex = db.get(ExamSession, eid)
        rep = exam_report(db, ex)
        alerts = [{"id": x.id, "type": x.type, "t": x.video_time_s, "confidence": x.confidence,
                   "description": x.description, "evidence": x.evidence_path}
                  for x in db.query(ExamAlert).filter_by(exam_id=eid).order_by(ExamAlert.video_time_s)]
        vid = ex.annotated_video_path
        db.close()
        rep["alerts"] = alerts
        rep["processing_seconds"] = round(time.time() - t0, 1)
        (out / "exam.json").write_text(json.dumps(rep, indent=1, default=str))
        ev = out / "evidence"
        ev.mkdir(exist_ok=True)
        for al in alerts:
            if al["evidence"] and Path(al["evidence"]).exists():
                shutil.copy(al["evidence"], ev / f"alert_{al['id']}_{al['type']}_t{int(al['t'])}.jpg")
        if vid and Path(vid).exists():
            shutil.copy(vid, out / "exam_annotated.mp4")
        with open(out / "exam_alerts.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "time_s", "type", "confidence", "description"])
            for al in alerts:
                w.writerow([al["id"], al["t"], al["type"], al["confidence"], al["description"]])
        summary["exam"] = {"alerts": len(alerts), "by_type": rep["by_type"], "samples": rep["samples"],
                           "error": rep["last_error"], "processing_seconds": rep["processing_seconds"]}
        print("exam:", summary["exam"], flush=True)

    summary["finished"] = datetime.now().isoformat(timespec="seconds")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return 0


def _dummy_course(db) -> int:
    from app.models import Course

    c = Course(code="NONE", name="(no course)")
    db.add(c)
    db.commit()
    return c.id


def _review_sheet(reviews: list[dict], path: Path) -> None:
    """Contact sheet of review crops with the candidate name, for a quick human check."""
    import cv2
    import numpy as np

    tiles = []
    for r in reviews[:40]:
        if not r["crop"] or not Path(r["crop"]).exists():
            continue
        img = cv2.imread(r["crop"])
        img = cv2.resize(img, (160, 160))
        cv2.rectangle(img, (0, 130), (160, 160), (30, 30, 30), -1)
        cv2.putText(img, f"{(r['candidate'] or '')[:18]}", (4, 143), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(img, f"{r['similarity']:.2f} n={r['observations']}", (4, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (200, 200, 200), 1)
        tiles.append(img)
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(path), np.vstack(rows))


if __name__ == "__main__":
    raise SystemExit(main())
