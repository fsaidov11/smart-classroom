"""Activity and exam agents: rule logic (pure) and the HTTP workflow (fake observer, in-memory video)."""
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.agents.activity.analysis import ActivityAggregator, ActivityConfig, summarize
from app.agents.exam.rules import ExamRuleEngine, ExamRules, Zone
from app.config import get_settings
from app.vision.detector import Detection, YoloxDetector
from app.vision.observe import FrameObservation, PersonObs
from app.vision.pose import hand_raised
from app.vision.sources import ListFrameSource
from app.vision.tracker import IoUTracker
from tests.conftest import sharp_frame

W, H = 1920, 1080


def person(tid, x=100, y=300, face=True, pitch=-15.0, yaw=0.0, phone=False, hand=None, w=200, h=400):
    p = PersonObs(tid, (x, y, x + w, y + h), 0.9)
    if face:
        p.face_box = (x + 70, y + 20, x + 130, y + 80)
        p.pitch, p.yaw = pitch, yaw
    p.phone, p.phone_score = phone, (0.6 if phone else 0.0)
    p.hand_raised = hand
    return p


def obs(t, persons, phones=(), pose=False):
    return FrameObservation(t, W, H, list(persons), list(phones), pose)


# ------------------------------------------------------------------ activity analysis
def test_activity_window_shares_and_head_down_relative_to_room():
    agg = ActivityAggregator(ActivityConfig(window_s=10, min_consecutive=2))
    # camera above the board: everyone's normal pitch is about -15; person 3 looks down (-50)
    for t in range(0, 10, 2):
        assert agg.add(obs(t, [person(1), person(2, yaw=60), person(3, pitch=-50)])) is None
    w = agg.add(obs(10, [person(1)]))
    assert w is not None and w.samples == 5 and w.visibility == "ok"
    assert w.facing_front_share == pytest.approx(1 / 3, abs=0.01)  # person 2 turned, person 3 head down
    assert w.head_down_share == pytest.approx(1 / 3, abs=0.01)
    assert w.hand_raise_events is None  # no pose model -> "not measured", never 0
    assert any("not measured" in n for n in w.notes)


def test_activity_phone_needs_consecutive_samples():
    agg = ActivityAggregator(ActivityConfig(window_s=100, min_consecutive=2))
    agg.add(obs(0, [person(1, phone=True), person(2, phone=True)]))
    agg.add(obs(2, [person(1, phone=True), person(2)]))  # person 2: a single-sample flicker
    w = agg.flush()
    assert w.phone_events == 1


def test_activity_hidden_faces_mark_low_visibility():
    agg = ActivityAggregator(ActivityConfig(window_s=100))
    for t in range(3):
        agg.add(obs(t, [person(1, face=False), person(2, face=False), person(3)]))
    w = agg.flush()
    assert w.visibility == "low" and w.faces_visible_share == pytest.approx(1 / 3, abs=0.01)
    s = summarize([w.as_dict()])
    assert s["windows_with_good_visibility"] == 0 and s["facing_front_share"] is None


def test_activity_counts_hands_when_pose_available():
    agg = ActivityAggregator(ActivityConfig(window_s=100, min_consecutive=2))
    for t in range(3):
        agg.add(obs(t, [person(1, hand=True), person(2, hand=False)], pose=True))
    assert agg.flush().hand_raise_events == 1


def test_hand_raised_from_keypoints():
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    kp[0] = [100, 100, 0.9]  # nose
    kp[1], kp[2] = [95, 95, 0.9], [105, 95, 0.9]
    kp[5], kp[6] = [70, 150, 0.9], [130, 150, 0.9]  # shoulders
    kp[7], kp[8] = [60, 200, 0.9], [140, 200, 0.9]  # elbows down
    kp[9], kp[10] = [60, 250, 0.9], [140, 250, 0.9]  # wrists down
    assert hand_raised(kp) is False
    kp[8], kp[10] = [140, 120, 0.9], [145, 50, 0.9]  # right arm up
    assert hand_raised(kp) is True
    kp[:, 2] = 0.1
    assert hand_raised(kp) is None  # too uncertain to say


def test_tracker_keeps_ids_and_starts_new_ones():
    tr = IoUTracker()
    a = tr.update([(0, 0, 100, 200), (500, 0, 600, 200)])
    b = tr.update([(505, 5, 605, 205), (10, 0, 110, 200)])
    assert b == [a[1], a[0]]
    c = tr.update([(1000, 0, 1100, 200)])
    assert c[0] not in a


# ------------------------------------------------------------------ exam rules
def phone_det(x=150, y=500, score=0.6):
    return Detection("cell_phone", score, (x, y, x + 30, y + 50))


def test_exam_phone_needs_three_of_five_samples_and_cooldown():
    eng = ExamRuleEngine(ExamRules(cooldown_s=60))
    seq = [True, False, True, False, True]  # 3 of 5 -> alert on the 5th sample
    alerts = []
    for t, on in enumerate(seq):
        alerts += eng.update(obs(t, [person(1, phone=on)]))
    assert [a.type for a in alerts] == ["phone_visible"]
    assert "person #1" in alerts[0].description and "cheat" not in alerts[0].description.lower()
    for t in range(5, 20):  # still visible: cooldown suppresses repeats
        alerts += eng.update(obs(t, [person(1, phone=True)]))
    assert len(alerts) == 1
    for t in range(70, 75):
        alerts += eng.update(obs(t, [person(1, phone=True)]))
    assert len(alerts) == 2


def test_exam_single_phone_flicker_is_ignored():
    eng = ExamRuleEngine(ExamRules())
    out = []
    for t in range(10):
        out += eng.update(obs(t, [person(1, phone=(t == 4))]))
    assert out == []


def test_exam_phone_on_desk_without_person():
    eng = ExamRuleEngine(ExamRules())
    out = []
    for t in range(3):
        out += eng.update(obs(t, [person(1, x=1500)], phones=[phone_det(x=200, y=900)]))
    assert len(out) == 1 and "not next to a detected person" in out[0].description


def test_exam_phone_evidence_survives_a_person_track_change():
    engine = ExamRuleEngine(ExamRules())
    alerts = []
    for t, people in enumerate(([person(1)], [], [person(2)], [person(2)], [person(3)])):
        phone = phone_det(x=175 + t * 2, y=510)
        alerts.extend(engine.update(obs(t, people, phones=[phone])))

    assert len(alerts) == 1
    assert alerts[0].t == 2 and "person #2" in alerts[0].description
    assert alerts[0].boxes == [phone_det(x=179, y=510).box, person(2).box]


def test_exam_tracks_two_phones_at_the_same_desk_separately():
    engine = ExamRuleEngine(ExamRules())
    nearby = person(1, x=90)
    phones = [phone_det(x=165), phone_det(x=205)]
    alerts = [alert for t in range(4) for alert in engine.update(obs(t, [nearby], phones=phones))]
    assert len(alerts) == 2 and alerts[0].key != alerts[1].key
    assert {alert.boxes[0] for alert in alerts} == {phone.box for phone in phones}


def test_detailed_phone_detection_requires_phone_to_be_the_best_class():
    detector = YoloxDetector.__new__(YoloxDetector)
    detector.input_name, detector.size, detector.score_thr, detector.nms_iou = 'image', 32, .25, .45
    detector.class_thr = {'cell_phone': .30}
    detector.nms_iou_by_label = {}
    detector._grids, detector._strides = detector._make_grids(detector.size)
    output = np.zeros((1, detector._grids.shape[1], 85), dtype=np.float32)
    output[0, 0, 4] = 1
    output[0, 0, 5 + 67] = .7
    output[0, 0, 5 + 65] = .9  # the detector prefers a different COCO class

    class Session:
        def run(self, *_):
            return [output.copy()]

    detector.session = Session()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    # v0.4: a phone must win against ALL classes by default (a mouse or remote is not a phone)
    assert 'cell_phone' not in [item.label for item in detector.detect(image)]
    assert 'cell_phone' not in [item.label for item in detector.detect(image, check_phone_class=True)]
    output[0, 0, 5 + 65] = .4
    assert [item.label for item in detector.detect(image, check_phone_class=True)] == ['cell_phone']


def test_exam_extra_person_requires_persistence():
    eng = ExamRuleEngine(ExamRules(expected_people=2, extra_person_min_samples=3))
    out = []
    out += eng.update(obs(0, [person(1), person(2), person(3)]))
    out += eng.update(obs(1, [person(1), person(2)]))  # streak broken
    for t in range(2, 5):
        out += eng.update(obs(t, [person(1), person(2), person(3, x=900)]))
    assert [a.type for a in out] == ["extra_person"]


def test_exam_restricted_zone():
    eng = ExamRuleEngine(ExamRules(restricted_zones=[Zone("teacher desk", 0.8, 0.0, 1.0, 1.0)], zone_min_samples=2))
    out = []
    for t in range(3):
        out += eng.update(obs(t, [person(1, x=1700), person(2, x=100)]))
    assert len(out) == 1 and "teacher desk" in out[0].description and "#1" in out[0].description


def test_exam_head_turns_off_by_default_and_counted_when_enabled():
    yaws = [0, 60, 0, -60, 0, 60, 0, -60, 0]
    off = ExamRuleEngine(ExamRules())
    on = ExamRuleEngine(ExamRules(head_turns_enabled=True, head_turn_count=4, head_turn_window_s=60))
    a_off, a_on = [], []
    for t, y in enumerate(yaws):
        a_off += off.update(obs(t, [person(1, yaw=y)]))
        a_on += on.update(obs(t, [person(1, yaw=y)]))
    assert a_off == [] and [a.type for a in a_on] == ["repeated_head_turns"]


def test_exam_close_interaction_when_enabled():
    eng = ExamRuleEngine(ExamRules(interaction_enabled=True, interaction_min_samples=3))
    out = []
    for t in range(3):
        left = person(1, x=100, yaw=40)  # turned toward the image's right
        right = person(2, x=220, yaw=-40)  # turned toward the image's left
        out += eng.update(obs(t, [left, right]))
    assert [a.type for a in out] == ["close_interaction"]
    away = ExamRuleEngine(ExamRules(interaction_enabled=True, interaction_min_samples=3))
    out = []
    for t in range(5):  # same neighbours looking AWAY from each other: no alert
        out += away.update(obs(t, [person(1, x=100, yaw=-40), person(2, x=220, yaw=40)]))
    assert out == []


def test_rules_roundtrip():
    r = ExamRules.from_dict({"expected_people": 30, "restricted_zones": [{"name": "door", "x1": 0, "y1": 0, "x2": .1, "y2": .3}],
                             "unknown_key": 1})
    assert r.expected_people == 30 and r.restricted_zones[0].name == "door"
    assert ExamRules.from_dict(r.as_dict()).as_dict() == r.as_dict()


# ------------------------------------------------------------------ HTTP workflow
class ScriptedObserver:
    pose = None

    def __init__(self, script):
        self.script = list(script)

    def observe(self, frame, t):
        persons, phones = self.script.pop(0) if self.script else ([], [])
        return obs(t, persons, phones)


def install(client, agent_name, script):
    agent = getattr(client.app.state, agent_name)
    agent.observer_factory = lambda: ScriptedObserver(script)
    agent.source_factory = lambda src, interval: __import__("app.vision.sources", fromlist=["x"]).ListFrameSource(
        [sharp_frame() for _ in script], step_s=2.0)


def test_activity_api_flow(client, classroom_setup):
    sid = classroom_setup["session"]["id"]
    script = [([person(1), person(2, yaw=70)], []) for _ in range(6)] + [([person(1, phone=True)], [])] * 3
    install(client, "activity", script)
    r = client.post(f"/api/sessions/{sid}/activity/start", json={"duration_minutes": 5, "window_seconds": 10})
    assert r.status_code == 200, r.text
    client.app.state.registry.wait(("activity", sid), 10)
    rep = client.get(f"/api/sessions/{sid}/activity").json()
    run = rep["runs"][0]
    assert run["status"] == "finished" and run["samples"] == 9
    assert len(run["windows"]) >= 2 and run["summary"]["phone_events"] == 1
    assert "student" not in str(run["windows"]).lower() and rep["limitations"]
    events = client.get("/api/events?agent=activity").json()
    assert len(events) == len(run["windows"])


def make_exam(client, setup, **rules):
    body = {"exam_code": "CS301-FINAL", "classroom_id": setup["room"]["id"], "supervisor_name": "Test Supervisor",
            "duration_minutes": 60, "rules": {"expected_people": 2, "extra_person_min_samples": 2, **rules}}
    r = client.post("/api/exams", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_exam_api_flow(client, classroom_setup):
    ex = make_exam(client, classroom_setup)
    script = [([person(1, phone=True), person(2)], [])] * 4 + [([person(1), person(2), person(3, x=900)], [])] * 2
    install(client, "exam", script)
    assert client.post(f"/api/exams/{ex['id']}/monitor/start").status_code == 200
    client.app.state.registry.wait(("exam", ex["id"]), 10)
    alerts = client.get(f"/api/exams/{ex['id']}/alerts").json()
    assert sorted(a["type"] for a in alerts) == ["extra_person", "phone_visible"]
    a = next(a for a in alerts if a["type"] == "phone_visible")
    assert a["has_evidence"] and a["status"] == "pending"
    img = client.get(f"/api/alerts/{a['id']}/evidence")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"

    r = client.post(f"/api/alerts/{a['id']}/review", json={"decision": "false_positive", "reviewer": "Test Supervisor",
                                                           "comment": "calculator"})
    assert r.status_code == 200 and r.json()["status"] == "false_positive"
    assert client.post(f"/api/alerts/{a['id']}/review", json={"decision": "pending", "reviewer": "x"}).status_code == 422
    rep = client.get(f"/api/exams/{ex['id']}/report").json()
    assert rep["status"] == "ended" and rep["alerts_total"] == 2 and rep["unreviewed"] == 1
    assert "not a finding" in rep["note"]
    assert "calculator" in client.get(f"/api/exams/{ex['id']}/report.csv").text
    from app.db import new_session
    from app.reports.pdf import exam_report_html
    page = exam_report_html(new_session(), ex["id"])  # the PDF's page: figures, verdict, pending count
    assert "Exam report" in page and "Events recorded" in page and "Awaiting review: 1" in page
    assert "Ожидают проверки: 1" in exam_report_html(new_session(), ex["id"], "ru")
    assert client.post(f"/api/exams/{ex['id']}/monitor/start").status_code == 409  # ended


def test_exam_reports_model_start_failure_and_remains_scheduled(client, classroom_setup):
    exam = make_exam(client, classroom_setup)

    def fail_to_load():
        raise OSError("internal model download error")

    client.app.state.exam.observer_factory = fail_to_load
    path = f"/api/exams/{exam['id']}"
    response = client.post(f"{path}/monitor/start")
    assert response.status_code == 503
    assert "could not load its vision models" in response.json()["detail"]
    assert "internal model download error" not in response.text
    status = client.get(path).json()
    assert status["status"] == "scheduled" and not status["running"] and status["samples"] == 0


def test_exam_uses_detailed_detector_only_when_selected(client, classroom_setup):
    exam = make_exam(client, classroom_setup, phone_detail=True)
    install(client, 'exam', [([], [])])
    agent = client.app.state.exam
    selected = []
    standard = agent.observer_factory

    def detail():
        selected.append('detail')
        return standard()

    agent.detail_observer_factory = detail
    assert client.post(f"/api/exams/{exam['id']}/monitor/start").status_code == 200
    client.app.state.registry.wait(('exam', exam['id']), 5)
    assert selected == ['detail']

    standard_exam = make_exam(client, classroom_setup)
    assert client.post(f"/api/exams/{standard_exam['id']}/monitor/start").status_code == 200
    client.app.state.registry.wait(('exam', standard_exam['id']), 5)
    assert selected == ['detail']


def test_live_exam_requires_new_frames_and_starts_fresh_after_a_camera_gap(client, classroom_setup, monkeypatch):
    from app.vision import sources

    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(sources, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(sources._Grabber, '_run', lambda self: None)
    monkeypatch.setattr(get_settings(), 'exam_sample_interval_s', 0.05)
    hub = sources.CameraHub()
    exam = make_exam(client, classroom_setup)
    agent = client.app.state.exam
    agent.source_factory = lambda source, interval: hub.open(source, interval, consumer='exam')
    phone = Detection('cell_phone', 0.6, (10, 10, 24, 35))
    agent.observer_factory = lambda: ScriptedObserver([([], [phone])] * 5)
    path = f"/api/exams/{exam['id']}"

    assert client.post(f'{path}/monitor/start').status_code == 200
    try:
        grabber, = hub._grabbers.values()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)

        def publish(at, expected_samples):
            clock.now = at
            grabber._publish(frame)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                samples = client.get(path).json()['samples']
                if samples >= expected_samples:
                    assert samples == expected_samples
                    return
                time.sleep(0.02)
            pytest.fail(f'Exam did not analyse sample {expected_samples}')

        publish(100.1, 1)
        time.sleep(0.25)
        assert client.get(path).json()['samples'] == 1
        assert client.get(f'{path}/alerts').json() == []

        publish(100.2, 2)
        publish(108.0, 3)
        assert client.get(f'{path}/alerts').json() == []
        publish(108.1, 4)
        assert client.get(f'{path}/alerts').json() == []
        publish(108.2, 5)
        alerts = client.get(f'{path}/alerts').json()
        assert [(alert['type'], alert['video_time_s']) for alert in alerts] == [('phone_visible', 8.2)]
    finally:
        assert client.post(f'{path}/monitor/stop').status_code == 200


def test_exam_snapshot_uses_its_recording_with_supervisor_access(client, classroom_setup, tmp_path, monkeypatch):
    recording = tmp_path / "exam.mp4"
    recording.touch()
    frame = np.full((50, 80, 3), 70, dtype=np.uint8)

    class WaitingRecording(ListFrameSource):
        @property
        def exhausted(self):
            return False

    def open_recording(source, interval):
        assert source == str(recording)
        return WaitingRecording([frame])

    created = client.post('/api/exams', json={
        'exam_code': 'RECORDING', 'classroom_id': classroom_setup['room']['id'],
        'supervisor_name': 'Test Supervisor', 'video_path': str(recording), 'keep_evidence': False,
    })
    assert created.status_code == 201
    path = f"/api/exams/{created.json()['id']}"
    assert created.json()['snapshot_url'] == f"{path.removeprefix('/api')}/snapshot.jpg"
    agent = client.app.state.exam
    agent.source_factory = open_recording
    agent.observer_factory = lambda: ScriptedObserver([([], [])])
    monkeypatch.setattr(get_settings(), 'teacher_key', 'exam-test-teacher')
    monkeypatch.setattr(get_settings(), 'supervisor_key', 'exam-test-supervisor')
    supervisor = {'X-API-Key': 'exam-test-supervisor'}
    teacher = {'X-API-Key': 'exam-test-teacher'}

    assert client.get(f'{path}/snapshot.jpg', headers=supervisor).status_code == 409
    assert client.post(f'{path}/monitor/start', headers=supervisor).status_code == 200
    try:
        deadline = time.monotonic() + 5
        while True:
            preview = client.get(f'{path}/snapshot.jpg', headers=supervisor)
            if preview.status_code == 200 or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        assert preview.status_code == 200
        assert preview.headers['cache-control'] == 'no-store'
        assert preview.headers['content-type'] == 'image/jpeg'
        image = cv2.imdecode(np.frombuffer(preview.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None and image.shape == frame.shape
        assert abs(float(image.mean()) - 70) < 2
        assert client.get(f'{path}/snapshot.jpg', headers=teacher).status_code == 403
    finally:
        assert client.post(f'{path}/monitor/stop', headers=supervisor).status_code == 200
    assert client.get(f'{path}/snapshot.jpg', headers=supervisor).status_code == 409


def test_exam_without_evidence_keeps_no_images(client, classroom_setup):
    r = client.post("/api/exams", json={"exam_code": "X", "classroom_id": classroom_setup["room"]["id"],
                                        "supervisor_name": "S", "keep_evidence": False})
    ex = r.json()
    install(client, "exam", [([person(1, phone=True)], [])] * 3)
    client.post(f"/api/exams/{ex['id']}/monitor/start")
    client.app.state.registry.wait(("exam", ex["id"]), 10)
    alerts = client.get(f"/api/exams/{ex['id']}/alerts").json()
    assert len(alerts) == 1 and not alerts[0]["has_evidence"]


def test_roles(client, classroom_setup, monkeypatch):
    from app.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "teacher_key", "t-key")
    monkeypatch.setattr(s, "supervisor_key", "s-key")
    T, S = {"X-API-Key": "t-key"}, {"X-API-Key": "s-key"}
    sid = classroom_setup["session"]["id"]
    assert client.get("/api/me", headers=T).json() == {"role": "teacher", "name": None, "member_id": None}
    assert client.get(f"/api/sessions/{sid}/attendance", headers=T).status_code == 200
    assert client.get("/api/courses", headers=T).status_code == 200  # read admin data
    assert client.post("/api/students", headers=T, json={"student_number": "Z", "full_name": "Z"}).status_code == 403
    # every key may read exams: reports, review, evidence and recordings (17 Dec); only mentors run them
    assert client.get("/api/exams", headers=T).status_code == 200
    assert client.post("/api/exams", headers=T, json={"exam_code": "T", "classroom_id": classroom_setup["room"]["id"],
                                                      "supervisor_name": "T"}).status_code == 403
    assert client.put("/api/proctor/criteria", headers=T, json={}).status_code == 403
    assert client.get("/api/exams", headers=S).status_code == 200
    assert client.get(f"/api/sessions/{sid}/attendance", headers=S).status_code == 200  # mentors run general classes too (14 Dec)
    assert client.get("/api/events", headers=T).status_code == 403  # integrations: admin only


def test_attendance_events_and_photo_attendance(client, engine, classroom_setup):
    from tests.conftest import face, jpeg_bytes, probe

    sid = classroom_setup["session"]["id"]
    engine.queue([face(probe({1: 0.8}), x=50), face(probe({2: 0.35}), x=300), face(probe({3: 0.9}), x=600, size=20)])
    r = client.post(f"/api/sessions/{sid}/attendance/photo", files={"image": ("class.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    assert r.json() == {"faces": 3, "too_small_or_blurry": 1, "newly_present": 1, "recognized": 1,
                        "sent_to_review": 1, "unknown": 0}
    summary = client.get(f"/api/sessions/{sid}/attendance").json()
    assert summary["counts"]["present"] == 1 and summary["counts"]["needs_review"] == 1
    ev = client.get("/api/events?agent=attendance").json()
    assert [e["type"] for e in ev] == ["attendance.present"]


def test_portal_import_with_fake_engine(client, engine, tmp_path):
    import cv2

    from app.attendance.portal_import import import_folder
    from tests.conftest import face, student_vec

    for n in ["Karimov Ali.jpg", "Karimov Ali(1).jpg", "Rahimova Madina.jpg", "Broken.jpg"]:
        cv2.imwrite(str(tmp_path / n), sharp_frame())
    (tmp_path / "Broken.jpg").write_bytes(b"x")
    engine.queue([face(student_vec(1))], [face(student_vec(1))], [face(student_vec(2))])
    rep = import_folder(tmp_path, "CV1", "Vision", engine=engine)
    assert len(rep.created) == 2 and rep.photos_added == 3 and len(rep.problems) == 1
    course = next(c for c in client.get("/api/courses").json() if c["code"] == "CV1")
    assert len(client.get(f"/api/courses/{course['id']}/students").json()) == 2


def test_expired_evidence_is_purged(client, classroom_setup):
    from datetime import timedelta
    from pathlib import Path

    from app.db import new_session
    from app.models import ExamAlert, ExamSession, utcnow

    ex = make_exam(client, classroom_setup)
    install(client, "exam", [([person(1, phone=True), person(2)], [])] * 3)
    client.post(f"/api/exams/{ex['id']}/monitor/start")
    client.app.state.registry.wait(("exam", ex["id"]), 10)
    alert = client.get(f"/api/exams/{ex['id']}/alerts").json()[0]
    assert alert["has_evidence"]
    assert client.post("/api/admin/purge-evidence").json() == {"removed_files": 0}  # still within 30 days

    db = new_session()
    row = db.get(ExamSession, ex["id"])
    row.monitoring_ended_at = utcnow() - timedelta(days=31)
    path = db.get(ExamAlert, alert["id"]).evidence_path
    db.commit()
    db.close()
    assert client.post("/api/admin/purge-evidence").json() == {"removed_files": 1}
    assert not Path(path).exists()
    assert client.get(f"/api/alerts/{alert['id']}/evidence").status_code == 404


# ------------------------------------------------------------------ one-click start in a room (mentor and admin)
def test_quick_start_class_and_exam(client, classroom_setup, monkeypatch):
    room = classroom_setup["room"]["id"]
    script = [([person(1), person(2)], []) for _ in range(40)]
    install(client, "activity", script)
    install(client, "exam", script)
    monkeypatch.setattr(get_settings(), "supervisor_key", "quick-mentor")
    mentor = {"X-API-Key": "quick-mentor"}
    # a mentor starts a general class with one click: the room's course is reused, no form
    r = client.post(f"/api/rooms/{room}/start", json={"mode": "class"}, headers=mentor)
    assert r.status_code == 201, r.text
    c = r.json()
    assert c["mode"] == "class" and c["url"] == f"#/lessons/{c['id']}/activity" and c["course"] == "Computer Vision"
    rooms = client.get("/api/proctor/rooms", headers=mentor).json()
    card = next(x for x in rooms if x["id"] == room)
    if card["lesson"]:                                                             # still running: the card says so, a second start is refused
        assert card["lesson"]["id"] == c["id"]
        assert client.post(f"/api/rooms/{room}/start", json={"mode": "exam"}, headers=mentor).status_code == 409
    client.app.state.registry.wait(("activity", c["id"]), 10)
    assert client.get(f"/api/sessions/{c['id']}/activity", headers=mentor).status_code == 200   # the mentor may open the class page
    # then an exam, also one click: no check-in, events from the start
    r = client.post(f"/api/rooms/{room}/start", json={"mode": "exam", "mentor": "Mr Test"}, headers=mentor)
    assert r.status_code == 201, r.text
    e = r.json()
    ex = client.get(f"/api/exams/{e['id']}", headers=mentor).json()
    assert ex["supervisor_name"] == "Mr Test" and ex["course_id"] == classroom_setup["course"]["id"]
    assert ex["rules"]["policy"]["exam_type"] == "paper"
    client.app.state.registry.wait(("exam", e["id"]), 10)
    assert "Mr Test" in client.get("/api/mentors", headers=mentor).json()  # offered next time


def test_class_keeps_the_teacher_picked_at_the_start(client):
    cam = client.post("/api/cameras", json={"name": "c", "source": "rtsp://10.0.0.9/s"}).json()
    room = client.post("/api/classrooms", json={"name": "Lab 3", "camera_id": cam["id"]}).json()
    install(client, "activity", [([person(1)], [])] * 3)
    r = client.post(f"/api/rooms/{room['id']}/start", json={"mode": "class", "mentor": "Ms Karimova"})
    assert r.status_code == 201, r.text
    from app.db import new_session
    from app.models import ClassSession
    assert new_session().get(ClassSession, r.json()["id"]).teacher_name == "Ms Karimova"
    assert client.get("/api/mentors").json()[0] == "Ms Karimova"
    client.app.state.registry.wait(("activity", r.json()["id"]), 10)


def test_quick_start_needs_a_camera_and_a_known_mode(client):
    room = client.post("/api/classrooms", json={"name": "Lab 9"}).json()
    assert client.post(f"/api/rooms/{room['id']}/start", json={"mode": "class"}).status_code == 409
    assert client.post(f"/api/rooms/{room['id']}/start", json={"mode": "party"}).status_code == 422
    assert client.post("/api/rooms/9999/start", json={"mode": "exam"}).status_code == 404


def test_quick_start_class_without_a_course_makes_a_general_one(client):
    cam = client.post("/api/cameras", json={"name": "c", "source": "rtsp://10.0.0.9/s"}).json()
    room = client.post("/api/classrooms", json={"name": "Lab 2", "camera_id": cam["id"]}).json()
    install(client, "activity", [([person(1)], [])] * 3)
    install(client, "exam", [([person(1)], [])] * 3)
    r = client.post(f"/api/rooms/{room['id']}/start", json={"mode": "class"})
    assert r.status_code == 201, r.text and r.json()["course"] == "General class · Lab 2"
    assert r.json()["course"] == "General class · Lab 2"
    client.app.state.registry.wait(("activity", r.json()["id"]), 10)
    r = client.post(f"/api/rooms/{room['id']}/start", json={"mode": "exam"})
    assert r.status_code == 201, r.text
    assert client.get(f"/api/exams/{r.json()['id']}").json()["rules"]["policy"]["exam_type"] == "pc_lab"   # a lab: computer lab exam
    client.app.state.registry.wait(("exam", r.json()["id"]), 10)


def test_personal_keys_sign_in_block_and_new_key(client):
    from app.api.deps import _SEEN
    admin = {"X-API-Key": "test-key"}
    r = client.post("/api/members", json={"name": "Mr Mentor", "role": "supervisor"}, headers=admin)
    assert r.status_code == 201
    m = r.json(); key = m["key"]
    assert m["key_hint"] == key[-4:] and len(key) >= 20
    me = client.get("/api/me", headers={"X-API-Key": key}).json()
    assert me == {"role": "supervisor", "name": "Mr Mentor", "member_id": m["id"]}
    assert client.get("/api/members", headers={"X-API-Key": key}).status_code == 403   # mentors don't manage people
    assert "key" not in client.get("/api/members", headers=admin).json()[0]            # never shown again
    assert client.post(f"/api/members/{m['id']}/block", headers=admin).json()["active"] is False
    assert client.get("/api/me", headers={"X-API-Key": key}).status_code == 401
    client.post(f"/api/members/{m['id']}/unblock", headers=admin)
    new = client.post(f"/api/members/{m['id']}/new-key", headers=admin).json()["key"]
    assert client.get("/api/me", headers={"X-API-Key": key}).status_code == 401       # the old key is dead
    assert client.get("/api/me", headers={"X-API-Key": new}).json()["name"] == "Mr Mentor"
    assert client.delete(f"/api/members/{m['id']}", headers=admin).status_code == 204
    assert client.get("/api/me", headers={"X-API-Key": new}).status_code == 401
    _SEEN.clear()
