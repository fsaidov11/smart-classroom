"""End-to-end attendance workflow through the HTTP API, with a fake engine and in-memory video."""
from tests.conftest import face, jpeg_bytes, probe, sharp_frame, student_vec


def run_attendance(client, session_id, frames_faces, engine):
    """Queue detections per frame, start the window and wait until all frames are processed."""
    for faces in frames_faces:
        engine.queue(faces)
        client.frames.append(sharp_frame())
    r = client.post(f"/api/sessions/{session_id}/attendance/start", json={"window_minutes": 5})
    assert r.status_code == 200, r.text
    client.app.state.runners.wait(session_id, timeout=10)
    return client.get(f"/api/sessions/{session_id}/attendance").json()


def states(summary):
    return {r["student_id"]: r["state"] for r in summary["students"]}


def test_requires_api_key(client):
    assert client.get("/api/students", headers={"X-API-Key": "wrong"}).status_code == 401


def test_camera_credentials_never_returned(client, classroom_setup):
    cams = client.get("/api/cameras").json()
    assert "secret" not in str(cams)


def test_full_workflow(client, engine, classroom_setup):
    s1, s2, s3 = classroom_setup["students"]
    sid = classroom_setup["session"]["id"]
    summary = run_attendance(client, sid, [
        [face(probe({1: 0.80}), x=50), face(probe({2: 0.38}), x=300)],  # s1 strong, s2 uncertain
        [face(probe({1: 0.78}))],                                         # s1 second sighting -> present
        [face(probe({1: 0.82}))],                                         # s1 again: no duplicate record
        [face(probe({9: 0.9}))],                                          # stranger: ignored
    ], engine)

    assert summary["status"] == "reviewing"
    assert states(summary) == {s1: "present", s2: "needs_review", s3: "not_recognized"}
    row1 = next(r for r in summary["students"] if r["student_id"] == s1)
    assert row1["method"] == "auto" and row1["similarity"] >= 0.45
    assert summary["pipeline"]["frames_processed"] == 4

    # Cannot finalize while an uncertain match is unresolved
    assert client.post(f"/api/sessions/{sid}/finalize", json={}).status_code == 409

    reviews = client.get(f"/api/sessions/{sid}/reviews").json()
    assert len(reviews) == 1 and reviews[0]["candidate_student_id"] == s2 and reviews[0]["has_crop"]
    crop = client.get(f"/api/reviews/{reviews[0]['id']}/crop")
    assert crop.status_code == 200 and crop.headers["content-type"] == "image/jpeg"
    assert client.post(f"/api/reviews/{reviews[0]['id']}/resolve", json={"confirm": True}).status_code == 200

    r = client.post(f"/api/sessions/{sid}/finalize", json={"mark_unrecognized_absent": True})
    assert r.status_code == 200 and r.json()["status"] == "finalized"
    final = client.get(f"/api/sessions/{sid}/attendance").json()
    assert states(final) == {s1: "present", s2: "present", s3: "absent"}
    assert final["counts"] == {"present": 2, "absent": 1, "excused": 0, "needs_review": 0, "not_recognized": 0}
    # review crops are deleted on finalize by default
    assert client.get(f"/api/reviews/{reviews[0]['id']}/crop").status_code == 404

    csv_text = client.get(f"/api/sessions/{sid}/attendance.csv").text
    assert csv_text.count("\n") == 4 and "absent" in csv_text

    # finalized sessions are locked
    assert client.put(f"/api/sessions/{sid}/attendance/{s3}", json={"status": "present"}).status_code == 409


def test_single_sighting_is_not_enough(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    summary = run_attendance(client, classroom_setup["session"]["id"], [[face(probe({1: 0.9}))]], engine)
    assert states(summary)[s1] == "not_recognized"


def test_same_student_twice_in_one_frame_sends_weaker_to_review(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    sid = classroom_setup["session"]["id"]
    summary = run_attendance(client, sid, [
        [face(probe({1: 0.7}), x=50), face(probe({1: 0.5}), x=300)],
    ], engine)
    reviews = client.get(f"/api/sessions/{sid}/reviews").json()
    assert [r["reason"] for r in reviews] == ["duplicate_in_frame"]
    assert states(summary)[s1] == "needs_review"


def test_auto_recognition_supersedes_earlier_review(client, engine, classroom_setup):
    s2 = classroom_setup["students"][1]
    sid = classroom_setup["session"]["id"]
    summary = run_attendance(client, sid, [
        [face(probe({2: 0.35}))], [face(probe({2: 0.8}))], [face(probe({2: 0.8}))],
    ], engine)
    assert states(summary)[s2] == "present"
    assert client.get(f"/api/sessions/{sid}/reviews").json() == []


def test_manual_decision_is_not_overwritten(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    sid = classroom_setup["session"]["id"]
    r = client.put(f"/api/sessions/{sid}/attendance/{s1}", json={"status": "excused", "note": "medical"})
    assert r.status_code == 200
    summary = run_attendance(client, sid, [[face(probe({1: 0.9}))]] * 3, engine)
    assert states(summary)[s1] == "excused"


def test_low_quality_faces_are_skipped(client, engine, classroom_setup):
    s1 = classroom_setup["students"][0]
    summary = run_attendance(client, classroom_setup["session"]["id"],
                             [[face(probe({1: 0.9}), size=30)]] * 3, engine)
    assert states(summary)[s1] == "not_recognized"
    assert summary["pipeline"]["faces_rejected_quality"] == 3


def test_cannot_start_twice_or_without_faces(client, engine, classroom_setup):
    sid = classroom_setup["session"]["id"]
    run_attendance(client, sid, [], engine)
    # finalize, then starting again is refused
    client.post(f"/api/sessions/{sid}/finalize", json={"mark_unrecognized_absent": False})
    assert client.post(f"/api/sessions/{sid}/attendance/start").status_code == 409

    course = client.post("/api/courses", json={"code": "EMPTY", "name": "No faces"}).json()
    st = client.post("/api/students", json={"student_number": "X1", "full_name": "No Photo"}).json()
    client.post(f"/api/courses/{course['id']}/enrollments", json={"student_ids": [st["id"]]})
    s = client.post("/api/sessions", json={"course_id": course["id"], "classroom_id": classroom_setup["room"]["id"]}).json()
    r = client.post(f"/api/sessions/{s['id']}/attendance/start")
    assert r.status_code == 409 and "registered face" in r.json()["detail"]


def test_enrollment_rejects_bad_photos(client, engine, classroom_setup):
    s1, s2, _ = classroom_setup["students"]
    img = {"image": ("f.jpg", jpeg_bytes(), "image/jpeg")}

    engine.queue([])  # no face
    assert client.post(f"/api/students/{s1}/faces", files=img).status_code == 422
    engine.queue([face(student_vec(1)), face(student_vec(1), x=300)])  # two faces
    assert client.post(f"/api/students/{s1}/faces", files=img).status_code == 422
    engine.queue([face(student_vec(1), size=50)])  # too small for a reference photo
    assert client.post(f"/api/students/{s1}/faces", files=img).status_code == 422
    engine.queue([face(student_vec(1))])  # s1's face registered under s2 -> mix-up detected
    r = client.post(f"/api/students/{s2}/faces", files=img)
    assert r.status_code == 409 and "another registered student" in r.json()["detail"]
    engine.queue([face(probe({1: 0.9}))])  # a second, consistent photo of s1 is fine
    assert client.post(f"/api/students/{s1}/faces", files=img).status_code == 201
    assert client.post(f"/api/students/{s1}/faces", files={"image": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 422


def test_erase_biometrics(client, classroom_setup):
    s1 = classroom_setup["students"][0]
    assert len(client.get(f"/api/students/{s1}/faces").json()) == 1
    assert client.delete(f"/api/students/{s1}/faces").status_code == 204
    assert client.get(f"/api/students/{s1}/faces").json() == []


def test_reports_in_three_languages_and_weekly(client, engine, classroom_setup):
    """Class report and weekly report: three languages, the main language setting, groups by faculty and year."""
    from datetime import date
    from app.db import new_session
    from app.reports.pdf import class_report_html, weekly_data, weekly_report_html
    s1, s2, s3 = classroom_setup["students"]
    sid, cid = classroom_setup["session"]["id"], classroom_setup["course"]["id"]
    run_attendance(client, sid, [[face(probe({1: 0.80}))], [face(probe({1: 0.79}))]], engine)
    r = client.patch(f"/api/courses/{cid}", json={"faculty": "Computer Science", "year": 1, "group_name": "CS-101"})
    assert r.status_code == 200 and r.json()["year"] == 1
    assert client.patch(f"/api/courses/{cid}", json={"year": 9}).status_code == 422

    assert client.get("/api/reports/settings").json()["language"] == "ru"  # default
    assert client.put("/api/reports/settings", json={"language": "xx"}).status_code == 422
    assert client.put("/api/reports/settings", json={"language": "tg"}).json()["language"] == "tg"
    st = client.get("/api/reports/settings").json()
    assert st["language"] == "tg" and st["faculties"] == ["Computer Science"]

    db = new_session()
    assert "Присутствовали: 1 из 3" in class_report_html(db, sid, "ru")
    assert "Ҳозир буданд: 1 аз 3" in class_report_html(db, sid, "tg")
    assert "Present: 1 of 3" in class_report_html(db, sid, "en")

    w = client.get("/api/reports/weekly").json()  # this week
    assert w["classes"] == 1 and w["attendance"] == 33 and w["low_groups"] == 1
    g = w["groups"][0]
    assert (g["faculty"], g["year"], g["group"], g["classes"]) == ("Computer Science", 1, "CS-101", 1)
    assert client.get("/api/reports/weekly?faculty=Law").json()["classes"] == 0
    assert client.get("/api/reports/weekly?week=nonsense").status_code == 422
    page = weekly_report_html(db, date.today(), "tg")
    assert "Ҳисоботи ҳафтаина" in page and "CS-101" in page and "class='low'" in page
    assert weekly_data(db, date(2020, 1, 6))["classes"] == 0
