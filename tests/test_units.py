import numpy as np
import pytest

from app.vision.matcher import Decision, Gallery, Thresholds
from app.vision.quality import check_quality
from app.vision.sources import mask_source
from tests.conftest import face, probe, sharp_frame, student_vec

T = Thresholds(accept=0.45, review=0.30, min_margin=0.05)


@pytest.fixture()
def gallery():
    # student 10 has two reference photos; matching uses the best one
    return Gallery({10: [student_vec(1), student_vec(4)], 20: [student_vec(2)], 30: [student_vec(3)]})


def test_clear_match_is_accepted(gallery):
    m = gallery.match(probe({1: 0.8}), T)
    assert m.decision is Decision.accept and m.student_id == 10
    assert m.score == pytest.approx(0.8, abs=1e-5)


def test_best_reference_photo_is_used(gallery):
    assert gallery.match(probe({4: 0.7}), T).student_id == 10


def test_mid_score_goes_to_review(gallery):
    m = gallery.match(probe({2: 0.38}), T)
    assert m.decision is Decision.review and m.student_id == 20 and m.reason == "low_score"


def test_low_score_is_rejected(gallery):
    m = gallery.match(probe({3: 0.2}), T)
    assert m.decision is Decision.reject and m.student_id is None


def test_ambiguous_between_two_students_goes_to_review(gallery):
    m = gallery.match(probe({2: 0.62, 3: 0.60}), T)
    assert m.decision is Decision.review and m.reason == "small_margin"


def test_empty_gallery():
    assert Gallery({}).match(probe({1: 1.0}), T).decision is Decision.reject


def test_dimension_mismatch_raises(gallery):
    with pytest.raises(ValueError):
        gallery.match(np.ones(10, np.float32), T)


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        Thresholds(accept=0.3, review=0.5, min_margin=0.0)


def test_quality_gate():
    frame = sharp_frame()
    kw = dict(min_face_px=48, min_det_score=0.6, min_blur_var=30)
    assert check_quality(frame, face(probe({1: 1})), **kw).ok
    assert check_quality(frame, face(probe({1: 1}), size=30), **kw).reason == "too_small"
    assert check_quality(frame, face(probe({1: 1}), score=0.3), **kw).reason == "low_detection_score"
    flat = np.full_like(frame, 128)
    assert check_quality(flat, face(probe({1: 1})), **kw).reason == "blurry"


def test_rtsp_credentials_are_masked():
    assert mask_source("rtsp://admin:p@ss@10.0.0.5:554/s1") == "rtsp://admin:***@10.0.0.5:554/s1"
    assert mask_source("0") == "0"


def test_video_file_source_samples_by_interval(tmp_path):
    import cv2

    from app.vision.sources import FileFrameSource, open_frame_source

    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(30):  # 3 seconds at 10 fps
        w.write(sharp_frame()[:48, :64])
    w.release()
    src = open_frame_source(path, sample_interval_s=1.0)
    assert isinstance(src, FileFrameSource) and not src.realtime
    frames = []
    while (f := src.next_frame()) is not None:
        frames.append(f)
    src.close()
    assert len(frames) == 3 and src.exhausted


def test_one_student_bent_over_the_desk_is_one_box():
    """Whole body and upper body of the same student become one box; a neighbour and a student behind stay."""
    from app.vision.detector import Detection
    from app.vision.observe import merge_body_parts
    body = Detection("person", 0.6, (1393, 453, 1587, 797))
    upper = Detection("person", 0.8, (1310, 434, 1515, 586))     # leaning over the desk, arms to the left
    neighbour = Detection("person", 0.9, (1600, 450, 1800, 800))
    behind = Detection("person", 0.7, (1420, 250, 1560, 480))    # a row further back: starts much higher
    out = merge_body_parts([body, upper, neighbour, behind])
    assert len(out) == 3 and upper not in out
    assert next(d for d in out if d.box == body.box).score == 0.8   # the stronger confidence is kept


def test_upper_body_alone_keeps_the_track():
    from app.vision.tracker import ByteTracker
    tr = ByteTracker()
    for t in range(4):
        ids = tr.update([(1393, 453, 1587, 797)], [0.8], float(t))
    first = ids[0]
    ids = tr.update([(1310, 434, 1515, 586)], [0.8], 4.0)   # only the bent-over upper body found
    assert ids[0] == first


def test_feet_under_the_desk_are_not_a_second_student():
    from app.vision.detector import Detection
    from app.vision.observe import merge_body_parts
    body = Detection("person", 0.8, (0, 0, 265, 600))
    feet = Detection("person", 0.5, (130, 370, 280, 600))   # 15 Dec: shoes boxed as "#292"
    neighbour = Detection("person", 0.8, (300, 0, 560, 600))
    out = merge_body_parts([body, feet, neighbour])
    assert feet not in out and len(out) == 2


def test_a_calculator_is_not_a_phone():
    import cv2
    import numpy as np
    from app.vision.observe import keypad_like
    frame = np.full((200, 400, 3), 235, np.uint8)
    cv2.rectangle(frame, (20, 20), (120, 180), (30, 30, 30), -1)          # calculator body
    for r in range(9):
        for c in range(5):
            cv2.rectangle(frame, (28 + c * 18, 60 + r * 13), (38 + c * 18, 66 + r * 13), (200, 200, 200), -1)  # keys
    cv2.rectangle(frame, (220, 20), (300, 180), (20, 20, 20), -1)         # a phone: a smooth dark screen
    assert keypad_like(frame, (20, 20, 120, 180)) and not keypad_like(frame, (220, 20, 300, 180))


def test_a_bag_is_not_a_person():
    import numpy as np
    from app.vision.observe import PersonObs
    from app.vision.observe import looks_human
    p = PersonObs(1, (0, 0, 100, 200), 0.8)
    p.kp = np.zeros((17, 3)); p.kp[:, 2] = 0.15                          # a bag: weak, scattered points
    assert not looks_human(p)
    p.kp[5] = (30, 60, 0.8); p.kp[6] = (75, 60, 0.8); p.kp[0] = (52, 30, 0.6)  # head over two shoulders
    assert looks_human(p)
