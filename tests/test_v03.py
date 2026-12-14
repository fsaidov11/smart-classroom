"""v0.3: track-level attendance, video-time windows, data management, photo import review,
data providers, ByteTrack, activity episodes, standing estimate, database upgrade."""
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text

from app.agents.activity.analysis import ActivityAggregator, ActivityConfig
from app.config import get_settings
from app.vision.pose import is_standing
from app.vision.tracker import ByteTracker
from tests.conftest import face, jpeg_bytes, probe, sharp_frame, student_vec
from tests.test_agents import obs, person


def img_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return cv2.imencode(".jpg", rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))[1].tobytes()


def run(client, engine, session_id, frames_faces, minutes=5):
    for faces in frames_faces:
        engine.queue(faces)
        client.frames.append(sharp_frame())
    r = client.post(f"/api/sessions/{session_id}/attendance/start", json={"window_minutes": minutes})
    assert r.status_code == 200, r.text
    client.app.state.runners.wait(session_id, timeout=20)
    return client.get(f"/api/sessions/{session_id}/attendance").json()


def video_session(client, setup, tmp_path, start=None):
    video = tmp_path / "lesson.dav"
    video.write_bytes(b"stand-in")  # frames come from the test frame source
    body = {"course_id": setup["course"]["id"], "classroom_id": setup["room"]["id"], "video_path": str(video)}
    if start:
        body["recording_started_at"] = start
    r = client.post("/api/sessions", json=body)
    assert r.status_code == 201, r.text
    return r.json()


@pytest.fixture()
def track_mode(monkeypatch):
    monkeypatch.setattr(get_settings(), "recognition_mode", "track")


# ------------------------------------------------------------------ attendance, track mode
def test_track_mode_averages_a_face_track(client, engine, classroom_setup, track_mode):
    s1, s2, s3 = classroom_setup["students"]
    a1, a2 = classroom_setup["axes"][s1], classroom_setup["axes"][s2]
    sid = classroom_setup["session"]["id"]
    frames = []
    for _ in range(4):  # same positions every frame -> two stable face tracks + one stranger
        frames.append([face(probe({a1: 0.42}), x=50), face(probe({a2: 0.33}), x=300), face(probe({}), x=500)])
    summary = run(client, engine, sid, frames)
    st = {r["student_id"]: r for r in summary["students"]}
    # 0.42 is below the single-frame accept threshold (0.45) but a stable 3+ frame track at 0.42
    # with a clear margin is accepted
    assert st[s1]["state"] == "present" and st[s1]["status_label"] == "Present"
    assert st[s2]["state"] == "needs_review" and st[s2]["status_label"] == "Pending verification"
    assert st[s3]["status_label"] == "Not automatically recognized"
    reviews = client.get(f"/api/sessions/{sid}/reviews").json()
    assert len(reviews) == 1 and reviews[0]["observations"] >= 3
    assert summary["counts"]["present"] == 1  # the stranger is not added to anyone


def test_one_or_two_sightings_are_not_enough_in_track_mode(client, engine, classroom_setup, track_mode):
    s1 = classroom_setup["students"][0]
    a1 = classroom_setup["axes"][s1]
    summary = run(client, engine, classroom_setup["session"]["id"], [[face(probe({a1: 0.9}))]] * 2)
    assert {r["student_id"]: r["state"] for r in summary["students"]}[s1] == "not_recognized"


def test_video_window_uses_video_time_and_recording_clock(client, engine, classroom_setup, tmp_path, track_mode):
    s1, s2, _ = classroom_setup["students"]
    a1, a2 = classroom_setup["axes"][s1], classroom_setup["axes"][s2]
    cs = video_session(client, classroom_setup, tmp_path, start="2026-10-13T09:25:00+05:00")
    frames = []
    for t in range(90):  # one frame per video second
        if 10 <= t < 14:
            frames.append([face(probe({a1: 0.9}))])
        elif 70 <= t < 75:  # after the 1-minute window: must not count
            frames.append([face(probe({a2: 0.9}))])
        else:
            frames.append([])
    summary = run(client, engine, cs["id"], frames, minutes=1)
    st = {r["student_id"]: r for r in summary["students"]}
    assert st[s1]["state"] == "present" and st[s2]["state"] == "not_recognized"
    assert st[s1]["video_time_s"] == 12  # decided at the 3rd observation
    rec = datetime.fromisoformat(str(st[s1]["recognized_at"]).replace("Z", "+00:00"))
    expect = datetime(2026, 10, 13, 4, 25, 12, tzinfo=timezone.utc)
    assert abs((rec.replace(tzinfo=rec.tzinfo or timezone.utc) - expect).total_seconds()) < 1
    assert summary["source"].startswith("recorded video")


def test_missing_video_file_is_a_clear_error(client, classroom_setup):
    r = client.post("/api/sessions", json={"course_id": classroom_setup["course"]["id"],
                                           "classroom_id": classroom_setup["room"]["id"],
                                           "video_path": "/nope/lesson.mp4"})
    assert r.status_code == 422 and "not found" in r.text


def test_confirmed_review_can_become_a_reference(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    a1 = classroom_setup["axes"][s1]
    sid = classroom_setup["session"]["id"]
    run(client, engine, sid, [[face(probe({a1: 0.35}))]])
    rv = client.get(f"/api/sessions/{sid}/reviews").json()[0]
    r = client.post(f"/api/reviews/{rv['id']}/resolve", json={"confirm": True, "add_reference": True})
    assert r.status_code == 200 and r.json()["reference_added"] is True
    faces = client.get(f"/api/students/{s1}/faces").json()
    assert [f["origin"] for f in faces].count("camera_confirmed") == 1


def test_csv_and_pdf_exports(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    sid = classroom_setup["session"]["id"]
    run(client, engine, sid, [[face(student_vec(classroom_setup["axes"][s1]))]] * 2)
    csv_text = client.get(f"/api/sessions/{sid}/attendance.csv").text
    assert "first_recognized_at" in csv_text and "Present" in csv_text and "Not automatically recognized" in csv_text
    pytest.importorskip("reportlab")
    r = client.get(f"/api/sessions/{sid}/attendance.pdf")
    assert r.status_code == 200 and r.content[:4] == b"%PDF"


# ------------------------------------------------------------------ data management
def test_student_edit_deactivate_and_delete_policy(client, engine, classroom_setup):
    s1, s2, s3 = classroom_setup["students"]
    a1 = classroom_setup["axes"][s1]
    r = client.patch(f"/api/students/{s2}", json={"full_name": "Renamed Student", "active": False})
    assert r.status_code == 200 and r.json()["full_name"] == "Renamed Student" and r.json()["active"] is False
    assert s2 not in [s["id"] for s in client.get(f"/api/courses/{classroom_setup['course']['id']}/students").json()]
    assert client.patch(f"/api/students/{s2}", json={"student_number": "S1-1"}).status_code == 409  # taken

    run(client, engine, classroom_setup["session"]["id"], [[face(student_vec(a1))]] * 2)
    r = client.delete(f"/api/students/{s1}", params={"confirm": "S1-1"})
    assert r.status_code == 409 and "deactivate" in r.text  # has attendance history
    assert client.delete(f"/api/students/{s3}", params={"confirm": "wrong"}).status_code == 422
    assert client.delete(f"/api/students/{s3}", params={"confirm": "S1-3"}).status_code == 204
    assert client.get(f"/api/students/{s3}").status_code == 404


def test_student_detail_and_single_face_delete(client, classroom_setup):
    s1 = classroom_setup["students"][0]
    d = client.get(f"/api/students/{s1}").json()
    assert len(d["faces"]) == 1 and any("only one reference photo" in w for w in d["warnings"])
    assert d["courses"][0]["code"] == "CS1"
    fid = d["faces"][0]["id"]
    assert client.delete(f"/api/students/{s1}/faces/{fid}").status_code == 204
    d = client.get(f"/api/students/{s1}").json()
    assert d["faces"] == [] and any("no reference photo" in w for w in d["warnings"])


def test_courses_classrooms_and_cameras(client, classroom_setup):
    c = classroom_setup["course"]
    room = client.post("/api/classrooms", json={"name": "B-204", "code": "B204", "building": "Main"}).json()
    assert room["camera_id"] is None and room["building"] == "Main"  # rooms may exist without a camera
    r = client.patch(f"/api/courses/{c['id']}", json={"term": "Fall 2026", "classroom_id": room["id"]})
    assert r.status_code == 200 and r.json()["term"] == "Fall 2026"
    s1 = classroom_setup["students"][0]
    assert client.delete(f"/api/courses/{c['id']}/enrollments/{s1}").status_code == 204
    assert client.delete(f"/api/courses/{c['id']}/enrollments/{s1}").status_code == 404
    c2 = client.post("/api/courses", json={"code": "MATH1", "name": "Calculus"}).json()
    client.post(f"/api/courses/{c2['id']}/enrollments", json={"student_ids": classroom_setup["students"]})
    d = client.get(f"/api/students/{classroom_setup['students'][1]}").json()
    assert {x["code"] for x in d["courses"]} == {"CS1", "MATH1"}  # one student, several courses
    r = client.patch(f"/api/classrooms/{room['id']}", json={"active": False})
    assert r.json()["active"] is False
    cam = classroom_setup["camera"]
    r = client.patch(f"/api/cameras/{cam['id']}", json={"active": False})
    assert r.status_code == 200 and r.json()["active"] is False and "secret" not in r.text


def test_teacher_cannot_change_admin_data_or_see_photos(client, classroom_setup, monkeypatch):
    monkeypatch.setattr(get_settings(), "teacher_key", "teach")
    s1 = classroom_setup["students"][0]
    h = {"X-API-Key": "teach"}
    assert client.patch(f"/api/students/{s1}", json={"full_name": "x"}, headers=h).status_code == 403
    fid = client.get(f"/api/students/{s1}").json()["faces"][0]["id"]
    assert client.get(f"/api/students/{s1}/faces/{fid}/image", headers=h).status_code == 403


# ------------------------------------------------------------------ photo import with review
def test_photo_import_needs_admin_confirmation(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    a1 = classroom_setup["axes"][s1]
    v10, v10b = student_vec(10), probe({10: 0.9})
    engine.queue([face(v10)], [face(v10b)], [face(student_vec(20), size=120), face(student_vec(21), x=300, size=110)],
                 [face(probe({a1: 0.8}))], [face(student_vec(30), size=40)])
    files = [("files", ("Valiev Ali.jpg", img_bytes(1), "image/jpeg")),
             ("files", ("Valiev Ali(1).jpg", img_bytes(2), "image/jpeg")),
             ("files", ("Group photo.jpg", img_bytes(3), "image/jpeg")),
             ("files", ("Wrong Name.jpg", img_bytes(4), "image/jpeg")),
             ("files", ("Tiny Face.jpg", img_bytes(5), "image/jpeg")),
             ("files", ("Valiev Ali - Copy.jpg", img_bytes(1), "image/jpeg")),  # same bytes as the first
             ("files", ("notes.txt", b"hello", "text/plain"))]
    r = client.post("/api/imports", files=files)
    assert r.status_code == 201, r.text
    b = r.json()
    st = [it["status"] for it in b["items"]]
    assert st == ["ok", "ok", "multiple_faces_ambiguous", "ok", "too_small", "duplicate_file", "unsupported"]
    items = b["items"]
    assert items[0]["proposal"] == {"action": "new", "full_name": "Valiev Ali", "student_number": "P-VALIEV-ALI"}
    assert items[3]["proposal"]["action"] == "existing" and items[3]["proposal"]["student_id"] == s1
    assert any("face matches" in n for n in items[3]["notes"])
    # nothing is enrolled before confirmation
    assert len(client.get("/api/students").json()) == 3
    assert client.get(f"/api/imports/{b['batch_id']}/photos/0").status_code == 200

    bad = client.post(f"/api/imports/{b['batch_id']}/confirm", json={"decisions": [{"index": 4, "action": "new"}]})
    assert bad.status_code == 422 and len(client.get("/api/students").json()) == 3

    course = classroom_setup["course"]["id"]
    decisions = [{"index": 0, "action": "new"}, {"index": 1, "action": "new"},
                 {"index": 3, "action": "skip"}]  # admin decides the 'Wrong Name' photo is a mix-up
    r = client.post(f"/api/imports/{b['batch_id']}/confirm", json={"decisions": decisions, "course_id": course})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["photos_added"] == 2 and [c["full_name"] for c in out["created_students"]] == ["Valiev Ali"]
    new_id = out["created_students"][0]["id"]
    assert len(client.get(f"/api/students/{new_id}/faces").json()) == 2  # several embeddings, one student
    assert new_id in [s["id"] for s in client.get(f"/api/courses/{course}/students").json()]
    assert client.get(f"/api/imports/{b['batch_id']}").status_code == 404  # staging photos removed


def test_photo_import_can_be_discarded(client, engine):
    engine.queue([face(student_vec(5))])
    b = client.post("/api/imports", files=[("files", ("A B.jpg", jpeg_bytes(), "image/jpeg"))]).json()
    assert client.delete(f"/api/imports/{b['batch_id']}").status_code == 204
    assert client.get(f"/api/imports/{b['batch_id']}").status_code == 404
    assert client.get("/api/students").json() == []


# ------------------------------------------------------------------ data providers
class FakeUniversity:
    name = "university"

    def __init__(self):
        from app.providers import CourseRecord, EnrollmentRecord, StudentRecord

        self.st = [StudentRecord("u1", "S1-1", "Student One (official)"), StudentRecord("u9", "U-9", "New Person")]
        self.co = [CourseRecord("c1", "CS1", "Computer Vision", term="Fall 2026")]
        self.en = [EnrollmentRecord("c1", "u1"), EnrollmentRecord("c1", "u9")]

    def students(self):
        return self.st

    def courses(self):
        return self.co

    def enrollments(self):
        return self.en


def test_provider_sync_is_idempotent_and_keeps_attendance(client, engine, classroom_setup):
    from app.db import new_session
    from app.models import AttendanceRecord, Student
    from app.providers import ManualDataProvider, ProviderNotConfigured, UniversityAPIProvider, sync

    s1 = classroom_setup["students"][0]
    run(client, engine, classroom_setup["session"]["id"], [[face(student_vec(classroom_setup["axes"][s1]))]] * 2)
    db = new_session()
    try:
        p = FakeUniversity()
        r1 = sync(db, p)
        assert (r1.students_created, r1.students_updated, r1.courses_created) == (1, 1, 0)
        r2 = sync(db, p)
        assert (r2.students_created, r2.students_updated, r2.enrollments_added) == (0, 0, 0)
        assert db.query(Student).count() == 4  # 3 existing + 1 new, no duplicates
        one = db.get(Student, s1)
        assert one.full_name == "Student One (official)" and one.external_id == "u1" and one.faces
        assert db.query(AttendanceRecord).filter_by(student_id=s1).count() == 1  # history untouched
        p.en = [p.en[0]]
        r3 = sync(db, p)
        assert r3.enrollments_missing_upstream  # reported, not deleted
        assert len(ManualDataProvider(db).students()) == 2
        with pytest.raises(ProviderNotConfigured):
            UniversityAPIProvider().students()
    finally:
        db.close()


# ------------------------------------------------------------------ tracking / activity
def test_bytetrack_keeps_id_through_low_confidence_and_ignores_flickers():
    tr = ByteTracker(confirm_hits=2, max_misses=3)
    box = (100, 100, 200, 300)
    assert tr.update([box], [0.9], 0) == [None]  # tentative
    tid = tr.update([box], [0.9], 1)[0]
    assert tid is not None
    assert tr.update([(105, 100, 205, 300)], [0.3], 2) == [tid]  # partly hidden: low score keeps the id
    assert tr.update([(800, 100, 900, 300)], [0.9], 3) == [None]  # a one-frame false detection gets no id
    for t in range(4, 8):
        tr.update([], [], t)
    assert tr.active() == [] and tr.created == 1


def test_activity_episodes_have_start_end_and_evidence_level():
    agg = ActivityAggregator(ActivityConfig(window_s=100, min_consecutive=2))
    for t in (0, 2, 4, 6):
        agg.add(obs(t, [person(1, phone=t in (2, 4, 6)), person(2, x=600, hand=t == 4)], pose=True))
    agg.flush()
    eps = [e for ep in agg.episodes.values() for e in ep.flush()]
    phone = [e for e in eps if e["type"] == "phone_visible"]
    assert len(phone) == 1 and phone[0]["start_s"] == 2 and phone[0]["end_s"] == 6 and phone[0]["evidence"] == "observed"
    assert not [e for e in eps if e["type"] == "hand_raised"]  # one sample is not an episode


def test_standing_estimate_from_keypoints():
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    kp[5, 1] = kp[6, 1] = 100  # shoulders
    kp[11, 1] = kp[12, 1] = 200  # hips
    kp[13, 1] = kp[14, 1] = 290  # knees well below the hips -> standing
    assert is_standing(kp) is True
    kp[13, 1] = kp[14, 1] = 215  # knees level with the hips -> seated
    assert is_standing(kp) is False
    kp[13:15, 2] = 0.1  # knees hidden behind a desk
    assert is_standing(kp) is None


# ------------------------------------------------------------------ upgrade of a v0.2 database
def test_v02_database_is_upgraded_in_place(tmp_path):
    from app.migrate import add_missing_columns

    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE students (id INTEGER PRIMARY KEY, student_number VARCHAR(64), "
                       "full_name VARCHAR(200), institution VARCHAR(200), active BOOLEAN, created_at DATETIME)"))
        c.execute(text("INSERT INTO students (student_number, full_name, active) VALUES ('2024001', 'Old Student', 1)"))
    added = add_missing_columns(eng)
    assert "students.data_source" in added and "students.external_id" in added
    with eng.connect() as c:
        row = c.execute(text("SELECT full_name, data_source FROM students")).one()
    assert tuple(row) == ("Old Student", "manual")
    assert add_missing_columns(eng) == []  # second run: nothing to do
    assert "data_source" in {col["name"] for col in inspect(eng).get_columns("students")}


# ------------------------------------------------------------------ recorded video for activity / exam
def test_exam_and_activity_on_recorded_video_write_annotated_videos(client, classroom_setup, tmp_path):
    from tests.test_agents import install

    video = tmp_path / "exam.mov"
    video.write_bytes(b"stand-in")
    body = {"exam_code": "VID", "classroom_id": classroom_setup["room"]["id"], "supervisor_name": "S",
            "video_path": str(video), "recording_started_at": "2026-10-12T13:13:00+05:00",
            "rules": {"extra_person_enabled": False}}
    ex = client.post("/api/exams", json=body).json()
    install(client, "exam", [([person(1, phone=True)], [])] * 4)
    r = client.post(f"/api/exams/{ex['id']}/monitor/start", json={"annotated_video": True})
    assert r.status_code == 200, r.text
    client.app.state.registry.wait(("exam", ex["id"]), 20)
    ex = client.get(f"/api/exams/{ex['id']}").json()
    assert ex["has_video"] and client.get(f"/api/exams/{ex['id']}/report").json()["source"] == "video: exam.mov"
    v = client.get(f"/api/exams/{ex['id']}/video")
    assert v.status_code == 200 and len(v.content) > 1000
    assert [a["type"] for a in client.get(f"/api/exams/{ex['id']}/alerts").json()] == ["phone_visible"]

    cs = video_session(client, classroom_setup, tmp_path)
    install(client, "activity", [([person(1, phone=True)], [])] * 3)
    r = client.post(f"/api/sessions/{cs['id']}/activity/start", json={"window_seconds": 10, "annotated_video": True})
    assert r.status_code == 200, r.text
    client.app.state.registry.wait(("activity", cs["id"]), 20)
    run = client.get(f"/api/sessions/{cs['id']}/activity").json()["runs"][0]
    assert run["has_video"] and run["source"] == "video: lesson.dav"
    assert run["episodes"] and run["episodes"][0]["type"] == "phone_visible"
    assert client.get(f"/api/sessions/{cs['id']}/activity/runs/{run['run_id']}/video").status_code == 200
