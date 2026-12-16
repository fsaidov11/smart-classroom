"""Proctoring: gaze dwell, identity binding, scoring. Pure logic, no models."""
import numpy as np

from app.agents.exam.rules import ExamRules
from app.proctor.engine import ProctorEngine
from app.proctor.identity import IdentityBook
from app.proctor.policy import ProctorPolicy
from app.vision.matcher import Gallery
from app.vision.observe import FrameObservation, PersonObs


def person(tid, x, yaw=0.0, pitch=-10.0, emb=None, face=True):
    p = PersonObs(tid, (x, 200, x + 100, 400), 0.9)
    if face:
        p.face_box = (x + 30, 210, x + 70, 260)
        p.yaw, p.pitch, p.roll, p.face_det_score = yaw, pitch, 0.0, 0.9
        p.embedding = emb
    return p


def hand_hidden(p):
    """A hand out of sight under the desk (head-down events need it)."""
    p.hands_hidden = True
    return p


def engine(**policy):
    book = IdentityBook(None, {}, accept=0.4, margin=0.1, min_faces=3, min_px=20)
    return ProctorEngine(ExamRules(), ProctorPolicy(**policy), book)


def run(eng, frames, dt=0.5):
    out, closed = [], []
    for i, persons in enumerate(frames):
        o = FrameObservation(i * dt, 1280, 720, persons)
        c, cl = eng.update(o)
        out += c
        closed += cl
    return out, closed


def test_short_glance_is_not_an_event():
    eng = engine()
    frames = [[person(1, 100), person(2, 300)]] * 20 + [[person(1, 100, yaw=45), person(2, 300)]] * 4 + [[person(1, 100), person(2, 300)]] * 10
    out, _ = run(eng, frames)  # 4 samples at 0.5 s = 1.5 s aside
    assert out == []


def test_long_look_at_neighbour_is_an_event_with_target_and_final_duration():
    eng = engine()
    base = [[person(1, 100), person(2, 300)]] * 30
    aside = [[person(1, 100, yaw=50), person(2, 300)]] * 14  # 7 s
    out, closed = run(eng, base + aside + base[:6])
    kinds = [c.type for c in out]
    assert kinds == ["gaze_aside"]
    assert out[0].track_id == 1 and "Unknown #2" in out[0].description
    assert closed and closed[0][1] >= 6


def test_looking_down_at_own_paper_is_never_flagged():
    eng = engine()
    frames = [[person(1, 100, pitch=-45), person(2, 300)]] * 200  # head down for 100 s
    assert run(eng, frames)[0] == []


def test_aside_and_down_is_the_stronger_event():
    eng = engine()
    base = [[person(1, 100), person(2, 300)]] * 30
    look = [[person(1, 100, yaw=-50, pitch=-35), person(2, 300)]] * 8
    out, _ = run(eng, base + look)
    assert [c.type for c in out] == ["gaze_aside_down"]


def test_repeated_short_glances_add_up():
    eng = engine()
    seq = [[person(1, 100), person(2, 300)]] * 30
    for _ in range(5):
        seq += [[person(1, 100, yaw=50), person(2, 300)]] * 3 + [[person(1, 100), person(2, 300)]] * 6
    out, _ = run(eng, seq)
    assert [c.type for c in out] == ["gaze_repeated"]


def test_scores_rank_people_and_dismissed_events_do_not_count():
    eng = engine()
    base = [[person(1, 100), person(2, 300)]] * 30
    out, _ = run(eng, base + [[person(1, 100, yaw=50), person(2, 300)]] * 14)
    for i, c in enumerate(out, 1):
        eng.register(i, c)
    (key, (score, n)), = eng.scores().items()
    assert key == ("t", 1) and score > 0 and n == 1
    eng.dismiss(1)
    assert eng.scores() == {}


def test_identity_needs_a_clear_match_and_one_student_one_track():
    rng = np.random.default_rng(1)
    a, b = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 512)).astype(np.float32))
    book = IdentityBook(Gallery({10: [a], 11: [b]}), {10: "Aziz", 11: "Madina"}, accept=0.4, margin=0.1,
                        min_faces=3, min_px=20)
    for i in range(8):
        noisy = a + 0.05 * rng.normal(size=512).astype(np.float32)
        book.update(FrameObservation(i, 1280, 720, [person(1, 100, emb=noisy / np.linalg.norm(noisy)),
                                                    person(2, 400, emb=np.ones(512, np.float32) / 22.6)]))
    assert book.identity(1).name == "Aziz" and book.identity(1).source == "face"
    assert book.identity(2).name is None  # an unrelated face is never named


def test_seat_memory_restores_name_when_the_track_id_changes():
    rng = np.random.default_rng(2)
    a = rng.normal(size=512).astype(np.float32); a /= np.linalg.norm(a)
    book = IdentityBook(Gallery({10: [a]}), {10: "Aziz"}, accept=0.4, margin=0.1, min_faces=3, min_px=20)
    for i in range(6):
        book.update(FrameObservation(i, 1280, 720, [person(1, 100, emb=a)]))
    assert book.identity(1).name == "Aziz"
    book.update(FrameObservation(9, 1280, 720, [person(7, 104, emb=None, face=False)]))  # lost, re-detected
    assert book.identity(7).name == "Aziz" and book.identity(7).source == "seat"


def test_lab_student_facing_own_screen_at_a_sharp_angle_is_never_flagged():
    """Live run 11 Dec: in the lab everyone faces a different wall; the room average made them 'look behind'."""
    eng = engine(exam_type="pc_lab")
    frames = [[person(1, 100, yaw=70), person(2, 300, yaw=-65), person(3, 500, yaw=0)]] * 240  # 2 minutes
    assert run(eng, frames)[0] == []


def test_same_gaze_event_is_not_repeated_within_the_cooldown():
    eng = engine()
    base = [[person(1, 100), person(2, 300)]] * 30
    look = [[person(1, 100, yaw=50), person(2, 300)]] * 10  # 5 s aside
    out, _ = run(eng, base + (look + base[:6]) * 4)  # four long looks within ~45 s
    assert [c.type for c in out] == ["gaze_aside"]


def test_nothing_is_raised_during_check_in_and_students_get_verified():
    rng = np.random.default_rng(3)
    a = rng.normal(size=512).astype(np.float32); a /= np.linalg.norm(a)
    book = IdentityBook(Gallery({10: [a]}), {10: "Aziz"}, accept=0.4, margin=0.1, min_faces=3, min_px=20)
    eng = ProctorEngine(ExamRules(), ProctorPolicy(), book)
    eng.phase = "checkin"
    frames = [[person(1, 100, emb=a), person(2, 300)]] * 30 + [[person(1, 100, yaw=55, emb=a), person(2, 300)]] * 12
    out, _ = run(eng, frames)
    assert out == [] and eng.verified[10][0] == "face"
    ci = eng.checkin(FrameObservation(0, 1280, 720, [person(1, 100)]))
    assert ci["phase"] == "checkin" and ci["verified"] == 1
    eng.begin()
    assert eng.phase == "exam"


def test_mentor_area_and_marked_mentor_are_never_tracked():
    eng = engine()
    eng.ignore_zones = [(0.0, 0.0, 0.2, 1.0)]  # left fifth of the picture: the mentor's desk
    o = FrameObservation(0, 1280, 720, [person(1, 50), person(2, 600), person(3, 900)])
    kept, staff = eng.split_staff(o)
    assert [p.track_id for p in kept.persons] == [2, 3] and [p.track_id for p in staff] == [1]
    eng.mark_staff(3)
    kept, staff = eng.split_staff(o)
    assert [p.track_id for p in kept.persons] == [2]


from app.vision.detector import Detection  # noqa: E402


def _with_hand(p, at):
    """Give a test person a body pose with one wrist at `at` (holding something there)."""
    k = np.zeros((17, 3), np.float32)
    x1, y1, x2, y2 = p.box
    k[0] = ((x1 + x2) / 2, y1 + 30, 0.9); k[5] = (x1 + 20, y1 + 60, 0.9); k[6] = (x2 - 20, y1 + 60, 0.9)
    k[9] = (at[0], at[1], 0.9)
    p.kp = k
    return p


def test_phone_pointed_at_a_monitor_is_a_red_flag_for_the_right_student_when_sitting_close():
    eng = engine()
    # Aziz (track 1) and Madina (track 2) sit close: their boxes overlap. The phone is in Aziz's half,
    # held in front of the monitor on his desk.
    monitor = Detection("tv", 0.8, (120, 120, 260, 220))
    phone = Detection("cell_phone", 0.6, (150, 170, 175, 210))
    frames = []
    for i in range(6):
        aziz = _with_hand(person(1, 100), (162, 200))
        o = FrameObservation(i * 0.5, 1280, 720, [aziz, person(2, 170)], [phone])
        o.objects = [monitor]
        frames.append(o)
    out = []
    for o in frames:
        c, _ = eng.update(o)
        out += c
    flags = [c for c in out if c.type == "phone_photo"]
    assert len(flags) == 1 and flags[0].track_id == 1 and flags[0].severity == "critical"
    assert "Red flag" in flags[0].description and "sit close" not in flags[0].description  # clearly his hand
    assert not [c for c in out if c.type == "phone_visible" and c.track_id == 1 and c.t >= flags[0].t]


def test_truly_ambiguous_phone_between_two_close_students_says_so():
    eng = engine()
    monitor = Detection("tv", 0.8, (120, 120, 260, 220))
    phone = Detection("cell_phone", 0.6, (150, 170, 175, 210))
    out = []
    for i in range(6):
        o = FrameObservation(i * 0.5, 1280, 720, [_with_hand(person(1, 100), (162, 200)), person(2, 130)], [phone])  # heavy overlap
        o.objects = [monitor]
        out += eng.update(o)[0]
    flag, = [c for c in out if c.type == "phone_photo"]
    assert "Unknown #1 and Unknown #2 sit close together" in flag.description


def test_phone_far_from_any_screen_is_not_a_photo():
    eng = engine()
    o = FrameObservation(0, 1280, 720, [person(1, 100)], [Detection("cell_phone", 0.6, (140, 330, 160, 370))])
    o.objects = [Detection("tv", 0.8, (800, 100, 950, 200))]
    for i in range(6):
        o.t = i * 0.5
        c, _ = eng.update(o)
        assert not [x for x in c if x.type == "phone_photo"]


from app.vision.observe import _looks_like_mouse, phone_holders  # noqa: E402


def test_mouse_beside_the_keyboard_is_not_a_phone_even_at_high_confidence():
    """Lab 1, 11 Dec: a mouse next to a keyboard scored 0.8 as 'cell_phone'."""
    keyboard = Detection("keyboard", 0.8, (910, 720, 1040, 870))
    mouse_like = Detection("cell_phone", 0.88, (839, 804, 892, 853))
    in_hands = Detection("cell_phone", 0.7, (930, 345, 963, 368))
    assert _looks_like_mouse(mouse_like, [], [keyboard])
    assert not _looks_like_mouse(in_hands, [], [keyboard])
    assert _looks_like_mouse(Detection("cell_phone", 0.6, (100, 100, 130, 120)), [Detection("mouse", 0.5, (98, 98, 132, 122))], [])


def test_phone_goes_to_the_person_whose_face_is_above_it_not_a_loose_box():
    holder = person(7, 1700)              # a student with a face, box 1700-1800
    loose = PersonObs(4, (1500, 200, 1810, 420), 0.6)  # a big box over a bag, no face
    phone = Detection("cell_phone", 0.8, (1735, 290, 1765, 320))
    assert phone_holders(phone, [loose, holder])[0][1].track_id == 7


def test_two_neighbours_turned_to_each_other_are_talking_and_both_count():
    eng = engine()
    base = [[person(1, 100), person(2, 260)]] * 30
    talk = [[person(1, 100, yaw=50), person(2, 260, yaw=-50)]] * 14  # facing each other for 7 s (5 s needed)
    out, _ = run(eng, base + talk)
    t = [c for c in out if c.type == "talking"]
    assert len(t) == 1 and set([t[0].track_id] + t[0].also) == {1, 2}
    for i, c in enumerate(out, 1):
        eng.register(i, c)
    sc = eng.scores()
    assert sc[("t", 1)][0] > 0 and sc[("t", 2)][0] > 0


def test_weak_close_up_phone_sightings_never_raise_an_alert():
    eng = engine()
    for i in range(10):
        o = FrameObservation(i, 1280, 720, [person(1, 100)])
        o.held_phones = [(1, Detection("cell_phone", 0.28, (140, 330, 160, 360)))]
        assert not [c for c in eng.update(o)[0] if c.type == "phone_held"]


def test_phone_lying_on_the_desk_in_front_belongs_to_that_student():
    seated = person(1, 600)  # box 600-700 x 200-400
    phone = Detection("cell_phone", 0.7, (640, 430, 670, 450))  # on the desk just below the box
    assert phone_holders(phone, [seated, person(2, 900)])[0][1].track_id == 1


def test_phone_visible_and_holding_a_phone_do_not_double_count():
    eng = engine()
    out = []
    for i in range(12):
        o = FrameObservation(i * 0.5, 1280, 720, [person(1, 100, pitch=-40)], [Detection("cell_phone", 0.7, (140, 330, 165, 360))])
        if i == 8:
            o.held_phones = [(1, Detection("cell_phone", 0.8, (140, 330, 165, 360)))]
        out += eng.update(o)[0]
    assert len([c for c in out if c.type in ("phone_visible", "phone_held")]) == 1


# ------------------------------------------------------------------ hands (pose)
from app.vision.observe import Observer  # noqa: E402
from app.vision.pose import hands_hidden, photo_pose  # noqa: E402


def kps(**pts):
    """17 MoveNet keypoints; give named points as (x, y); everything else unseen."""
    idx = dict(nose=0, ls=5, rs=6, le=7, re=8, lw=9, rw=10)
    k = np.zeros((17, 3), np.float32)
    for name, (x, y) in pts.items():
        k[idx[name]] = (x, y, 0.9)
    return k


BODY = dict(nose=(150, 100), ls=(120, 150), rs=(180, 150))


def test_photo_pose_is_both_hands_up_together_in_front():
    assert photo_pose(kps(**BODY, le=(115, 200), re=(185, 200), lw=(140, 150), rw=(165, 150))) is True
    # typing: hands together but low, at the desk
    assert photo_pose(kps(**BODY, le=(115, 200), re=(185, 200), lw=(140, 240), rw=(165, 240))) is False
    # a hand up for a question: one wrist above the head, the other down
    assert photo_pose(kps(**BODY, le=(115, 110), re=(185, 200), lw=(110, 40), rw=(185, 240))) is False
    # fixing a scarf / rubbing eyes: hands at the face
    assert photo_pose(kps(**BODY, le=(120, 150), re=(180, 150), lw=(145, 105), rw=(157, 105))) is False
    assert photo_pose(kps(**BODY)) is None  # arms not visible: cannot say


def test_hands_hidden_needs_visible_shoulders_and_no_wrists():
    assert hands_hidden(kps(**BODY, le=(115, 200), re=(185, 200))) is True
    assert hands_hidden(kps(**BODY, lw=(140, 240), rw=(165, 240))) is False
    assert hands_hidden(kps(nose=(150, 100))) is None


def _obs_with_hands(lw, rw, keyboard=None):
    p = person(1, 100)
    p.kp = kps(nose=(150, 220), ls=(120, 260), rs=(180, 260), lw=lw, rw=rw)
    ob = Observer.__new__(Observer)
    kb = [Detection("keyboard", 0.8, keyboard)] if keyboard else []
    return ob, p, kb


def test_a_phone_under_one_hand_with_the_other_hand_on_the_keyboard_is_a_mouse():
    ob, p, kb = _obs_with_hands(lw=(120, 330), rw=(260, 330), keyboard=(80, 310, 170, 350))
    mouse = Detection("cell_phone", 0.8, (250, 320, 275, 340))
    phones, held = ob._hand_check([mouse], ([], []), [p], kb, 0.0)
    assert phones == []


def test_a_phone_in_both_hands_is_kept():
    ob, p, kb = _obs_with_hands(lw=(140, 300), rw=(165, 300), keyboard=(400, 500, 500, 540))
    phone = Detection("cell_phone", 0.8, (140, 290, 165, 315))
    phones, _ = ob._hand_check([phone], ([], []), [p], kb, 0.0)
    assert phones == [phone]


def test_an_object_lying_on_the_same_desk_spot_is_learned_and_ignored():
    ob, p, kb = _obs_with_hands(lw=(140, 300), rw=(165, 300))
    p.kp[9, 2] = p.kp[10, 2] = 0.0  # hands not near it
    thing = Detection("cell_phone", 0.7, (600, 400, 625, 420))
    kept = [bool(ob._hand_check([thing], ([], []), [p], [], t)[0]) for t in range(0, 30, 2)]
    assert kept[0] is True and kept[-1] is False  # seen at first, learned as a desk object after ~15 s


def test_engine_raises_a_red_flag_for_the_photo_posture_and_hidden_hands_with_head_down():
    eng = engine()
    out = []
    for i in range(40):
        p = person(1, 100, pitch=-10 if i < 20 else -40)
        p.photo_pose = 20 <= i < 26
        p.hands_hidden = i >= 26
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, [p]))[0]
    kinds = [c.type for c in out]
    assert "photo_pose" in kinds and "hands_hidden" in kinds
    assert next(c for c in out if c.type == "photo_pose").severity == "critical"


def test_head_far_down_and_still_for_10_seconds_is_raised_but_writing_is_not():
    eng = engine()
    out = []
    for i in range(60):  # 30 s at 2 samples/s
        if i < 30:
            p = person(1, 100, pitch=-10 + (i % 3))                # normal: looking at the paper/screen
        else:
            p = hand_hidden(person(1, 100, pitch=-45))            # head far down, still, a hand under the desk
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, [p]))[0]
    assert [c.type for c in out if c.type == "head_down_still"] == ["head_down_still"]

    eng3 = engine()  # the same head down with both hands on the desk: thinking, not raised (mentors' rule)
    out3 = []
    for i in range(60):
        p = person(1, 100, pitch=-10 + (i % 3)) if i < 30 else person(1, 100, pitch=-45)
        out3 += eng3.update(FrameObservation(i * 0.5, 1280, 720, [p]))[0]
    assert not [c for c in out3 if c.type == "head_down_still"]

    eng2 = engine()
    out2 = []
    for i in range(80):  # writing: head moves down and up, never still 10 s far below the usual angle
        p = person(1, 100, pitch=-25 + 12 * ((i // 4) % 2), yaw=(i % 5) * 3)
        out2 += eng2.update(FrameObservation(i * 0.5, 1280, 720, [p]))[0]
    assert not [c for c in out2 if c.type == "head_down_still"]


def test_phone_at_the_hands_counts_from_a_lower_score_when_the_student_looks_down_at_it():
    eng = engine()
    out = []
    for i in range(30):
        down = i >= 20
        p = person(1, 100, pitch=-45 if down else -10)
        o = FrameObservation(i * 0.5, 1280, 720, [p])
        if i >= 20:
            o.held_phones = [(1, Detection("cell_phone", 0.36, (140, 330, 165, 360)))]
        out += eng.update(o)[0]
    assert [c.type for c in out if c.type == "phone_held"] == ["phone_held"]
    eng2 = engine()
    for i in range(30):
        o = FrameObservation(i * 0.5, 1280, 720, [person(1, 100, pitch=-10)])
        o.held_phones = [(1, Detection("cell_phone", 0.36, (140, 330, 165, 360)))]
        assert not [c for c in eng2.update(o)[0] if c.type == "phone_held"]


def test_pen_in_a_writing_hand_is_not_a_phone_but_a_real_phone_is():
    looker = person(1, 100, pitch=-35)
    looker.face_box = (130, 210, 176, 256)  # 46 px face
    writer = person(2, 400, pitch=-35)
    writer.face_box = (430, 210, 452, 232)  # 22 px face, back row
    assert Observer._is_phone(Detection("cell_phone", 0.37, (140, 330, 209, 365)), False, looker)   # 69x35, looking at it
    assert Observer._is_phone(Detection("cell_phone", 0.84, (140, 330, 186, 358)), True, looker)    # strong, both zooms
    assert not Observer._is_phone(Detection("cell_phone", 0.55, (440, 330, 455, 344)), False, writer)  # 15x14 pen
    assert not Observer._is_phone(Detection("cell_phone", 0.46, (440, 330, 448, 342)), False, writer)  # 8x12 pen
    assert not Observer._is_phone(Detection("cell_phone", 0.40, (140, 330, 176, 338)), False, looker)  # thin strip


def test_a_pen_is_not_a_phone_even_with_a_high_score():
    writer = person(2, 400, pitch=-35)
    assert not Observer._is_phone(Detection("cell_phone", 0.62, (440, 330, 452, 348)), False, writer)  # 12x18
    assert not Observer._is_phone(Detection("cell_phone", 0.70, (440, 330, 452, 348)), True, writer)


def _seated(tid, x, bow, jitter=0.0):
    """A student seen from the body pose only: head `bow` shoulder widths above the shoulder line."""
    p = person(tid, x, face=False)
    p.box = (x, 250, x + 100, 380)  # a seated student's box: wider than tall-ish (1.3)
    sw = 60.0
    p.kp = kps(nose=(x + 50 + jitter, 300 - bow * sw), ls=(x + 20, 300), rs=(x + 80, 300))
    p.kp[1] = (x + 45 + jitter, 300 - bow * sw - 5, 0.9)
    p.kp[2] = (x + 55 + jitter, 300 - bow * sw - 5, 0.9)
    return p


def test_head_bowed_onto_the_desk_with_the_face_hidden_is_raised_from_the_body_pose():
    # exam 30, room 404: the class sits at about +0.4, the student reading a phone on his laptop at -0.18
    eng = engine()
    out = []
    for i in range(50):
        people = [_seated(1, 100, 0.40), _seated(2, 300, 0.45), _seated(3, 500, 0.38),
                  hand_hidden(_seated(8, 700, -0.18, jitter=(i % 3) * 2))]
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, people))[0]
    hits = [c for c in out if c.type == "head_down_still"]
    assert [c.track_id for c in hits] == [8]
    assert "face hidden" in hits[0].description


def test_writing_close_to_the_class_norm_or_moving_is_not_head_bowed():
    eng = engine()
    out = []
    for i in range(60):
        people = [_seated(1, 100, 0.11), _seated(2, 300, 0.20), _seated(3, 500, 0.06),
                  _seated(4, 700, -0.10),                                  # writer, bowed a little (demo #3)
                  _seated(5, 900, -0.30, jitter=40 * ((i // 2) % 2))]      # bowed but moving: writing
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, people))[0]
    assert not [c for c in out if c.type == "head_down_still"]


def test_a_steady_weak_detection_becomes_a_track_but_a_passing_one_does_not():
    from app.vision.tracker import ByteTracker
    tr = ByteTracker()
    strong, slumped = (100, 100, 200, 300), (400, 300, 600, 420)
    ids = []
    for i in range(8):  # a student slumped on the desk scores ~0.45 every sample
        ids.append(tr.update([strong, slumped], [0.9, 0.45], i * 0.5))
    assert ids[0][1] is None and ids[-1][1] is not None
    assert next(t for t in tr.active() if t.id == ids[-1][1]).weak
    tr2 = ByteTracker()
    out = []
    for i in range(8):  # a weak flicker that comes and goes never becomes a person
        out.append(tr2.update([(400, 300, 600, 420)] if i % 2 == 0 else [], [0.45] if i % 2 == 0 else [], i * 0.5))
    assert all(x == [None] or x == [] for x in out)


def test_a_phone_found_by_the_second_look_is_reported_once_a_minute():
    eng = engine()
    out = []
    for i in range(40):
        o = FrameObservation(i * 0.5, 1280, 720, [person(5, 100)])
        if i in (4, 20, 39):  # answers from OWLv2 arrive now and then
            o.second_look = [(5, Detection("cell_phone", 0.41, (130, 330, 160, 345)))]
        out += eng.update(o)[0]
    hits = [c for c in out if c.type == "phone_held"]
    assert len(hits) == 1 and hits[0].track_id == 5 and "second check" in hits[0].description


def _box_person(tid, box):
    p = PersonObs(tid, box, 0.9)
    return p


def test_a_student_who_sat_and_stands_up_is_raised_but_the_walking_mentor_is_not():
    eng = engine()
    out = []
    for i in range(110):  # 55 s
        t = i * 0.5
        student = _box_person(3, (400, 300, 500, 420)) if t < 40 else _box_person(9, (395, 160, 505, 420))  # head up
        mentor = _box_person(7, (800 + 10 * i, 100, 880 + 10 * i, 300))  # always standing, walking
        out += eng.update(FrameObservation(t, 1920, 1080, [student, mentor]))[0]
    hits = [c for c in out if c.type == "stood_up"]
    assert len(hits) == 1 and hits[0].track_id in (3, 9)


def test_leaning_far_to_the_side_is_raised_against_the_students_own_position():
    eng = engine()
    out = []
    for i in range(90):  # 45 s: 30 s normal, then leaning right
        p = _seated(4, 300, 0.4)
        if i >= 60:
            p.kp[0][0] += 45; p.kp[1][0] += 45; p.kp[2][0] += 45   # head 0.75 shoulder widths to the right
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, [p, _seated(5, 600, 0.4), _seated(6, 900, 0.4)]))[0]
    hits = [c for c in out if c.type == "unnatural_pose"]
    assert [c.track_id for c in hits] == [4] and "right" in hits[0].description

    eng2 = engine()
    out2 = []
    for i in range(90):  # normal small movement only
        p = _seated(4, 300, 0.4, jitter=(i % 5) * 4)
        out2 += eng2.update(FrameObservation(i * 0.5, 1280, 720, [p]))[0]
    assert not [c for c in out2 if c.type == "unnatural_pose"]


def test_lesson_ratings_count_phone_and_head_on_desk_against_and_raised_hands_for():
    from app.agents.activity.ratings import BehaviourRater
    r = BehaviourRater()
    for i in range(200):  # 200 s at 1 sample/s
        good = person(1, 100, yaw=5, pitch=-10)
        good.hand_raised = i in (30, 31, 90)
        phone = person(2, 300, yaw=5, pitch=-40)
        phone.phone = i % 2 == 0          # phone half of the lesson
        passer = person(3, 600) if i < 60 else None
        r.add(FrameObservation(float(i), 1280, 720, [x for x in (good, phone, passer) if x is not None]))
    rows = {x["name"]: x for x in r.results()}
    assert rows["Person #1"]["level"] == "good" and rows["Person #1"]["hands_raised"] == 2
    assert rows["Person #2"]["score"] < rows["Person #1"]["score"] and rows["Person #2"]["phone_min"] > 1.5
    assert rows["Person #3"]["score"] is None and rows["Person #3"]["level"] == "not enough data"  # 1 min


def test_a_broken_track_in_the_same_seat_is_one_student_and_results_are_stable():
    from app.agents.activity.ratings import BehaviourRater
    r = BehaviourRater()
    for i in range(240):
        tid = 1 if i < 120 else 11          # the tracker lost the student halfway
        p = person(tid, 100 + (i % 3), yaw=5)
        p.phone = i >= 120
        r.add(FrameObservation(float(i), 1280, 720, [p, person(2, 500, yaw=5)]))
    first, again = r.results(), r.results()
    assert first == again
    names = sorted(x["name"] for x in first)
    assert names == ["Person #1", "Person #2"]
    one = next(x for x in first if x["name"] == "Person #1")
    assert one["seen_min"] == 4.0 and one["phone_min"] == 2.0


def _head_down_hands(tid, x, hands_up, face=False):
    """Seated, head bowed (+0.1), wrists either up at the head or down on the paper."""
    p = _seated(tid, x, 0.1)
    if face:
        p.face_box = (x + 30, 270, x + 70, 300)
        p.pitch, p.yaw = -35.0, 0.0
    hx, hy = x + 50, 300 - 0.1 * 60 - 3
    if hands_up:
        p.kp[9] = (hx - 20, hy + 10, 0.8); p.kp[10] = (hx + 20, hy + 12, 0.8)
    else:
        p.kp[9] = (x + 30, 360, 0.8); p.kp[10] = (x + 70, 362, 0.8)
    return p


def test_head_down_with_the_hands_at_the_head_for_10_s_is_a_watch_signal_but_writing_is_not():
    eng = engine()
    out = []
    for i in range(60):  # 30 s: writing for 10 s, then hands up at the head
        people = [hand_hidden(_head_down_hands(7, 100, hands_up=i >= 20)), _head_down_hands(8, 400, hands_up=False, face=True)]
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, people))[0]
    hits = [c for c in out if c.type == "head_hands"]
    assert [c.track_id for c in hits] == [7] and hits[0].severity == "watch"

    eng2 = engine()
    out2 = []
    for i in range(60):  # touches the face for 3 s now and then: not raised
        out2 += eng2.update(FrameObservation(i * 0.5, 1280, 720, [_head_down_hands(7, 100, hands_up=(i % 20) < 6)]))[0]
    assert not [c for c in out2 if c.type == "head_hands"]


def test_a_clearly_seen_face_covered_for_15_s_while_seated_is_a_watch_signal():
    eng = engine()
    out = []
    for i in range(160):  # 80 s: face visible for 60 s, then covered (hands / hood) for 20 s
        front = person(7, 100, pitch=-15)
        front.box = (100, 250, 230, 400)                     # seated, near the camera
        front.face_box = (140, 260, 180, 300) if i < 120 else None
        hand_hidden(front)
        back = person(9, 600, face=False)                     # face never clearly seen: proves nothing
        back.box = (600, 250, 700, 380)
        out += eng.update(FrameObservation(i * 0.5, 1280, 720, [front, back]))[0]
    hits = [c for c in out if c.type == "head_hands"]
    assert [c.track_id for c in hits] == [7] and "covered" in hits[0].description


def test_a_single_second_look_sighting_is_not_enough():
    eng = engine()
    out = []
    for i in range(40):
        o = FrameObservation(i * 0.5, 1280, 720, [person(5, 100)])
        if i == 4:  # once only, e.g. a paper corner
            o.second_look = [(5, Detection("cell_phone", 0.36, (130, 330, 160, 345)))]
        out += eng.update(o)[0]
    assert not [c for c in out if c.type == "phone_held"]



def test_a_phone_lying_flat_on_a_notebook_is_not_a_red_flag_for_anyone_around_it():
    # 14 Dec, room 403: a phone lying on the desk beside a blue notebook raised 8 red flags for 7 students
    eng = engine()
    book = Detection("book", 0.7, (300, 400, 380, 440))
    phone = Detection("cell_phone", 0.8, (385, 405, 410, 420))      # on the desk, level with the notebook
    out = []
    for i in range(40):
        people = [person(10 + (i // 8), 280), person(30, 420)]          # tracks change as people move around
        o = FrameObservation(i * 0.5, 1280, 720, people, [phone])
        o.objects = [book]
        out += eng.update(o)[0]
    assert not [c for c in out if c.type == "phone_photo"]


def test_a_phone_resting_in_one_spot_is_not_a_photo_even_at_the_hand_and_one_phone_flags_once():
    eng = engine()
    monitor = Detection("tv", 0.8, (120, 120, 260, 220))
    phone = Detection("cell_phone", 0.6, (150, 170, 175, 210))
    out = []
    for i in range(60):  # 30 s: the same phone in front of the screen, two students' hands near it in turn
        a = _with_hand(person(1 if i < 30 else 5, 100), (162, 200))
        o = FrameObservation(i * 0.5, 1280, 720, [a], [Detection("cell_phone", 0.6, (150 + (i % 2), 170, 175 + (i % 2), 210))])
        o.objects = [monitor]
        out += eng.update(o)[0]
    assert len([c for c in out if c.type == "phone_photo"]) == 1


def test_no_red_flag_without_a_hand_on_the_phone():
    eng = engine()
    monitor = Detection("tv", 0.8, (120, 120, 260, 220))
    phone = Detection("cell_phone", 0.6, (150, 170, 175, 210))
    out = []
    for i in range(6):
        o = FrameObservation(i * 0.5, 1280, 720, [_with_hand(person(1, 100), (400, 400))], [phone])  # hand far away
        o.objects = [monitor]
        out += eng.update(o)[0]
    assert not [c for c in out if c.type == "phone_photo"]


def test_a_running_loop_can_be_given_more_time():
    import threading, time as _t
    from app.agents.base import FrameLoop

    class Src:
        realtime, exhausted = True, False
        def next_frame(self): return np.zeros((4, 4, 3), np.uint8)
        def timestamp(self): return 0.0
        def close(self): pass
    steps = []
    lp = FrameLoop("t", Src(), 0.01, 0.3, lambda f, t: steps.append(t), lambda err, stopped: None)
    th = threading.Thread(target=lp.run); th.start()
    _t.sleep(0.1); lp.max_s += 0.4          # extended while running
    th.join(timeout=3)
    assert not th.is_alive() and _t.monotonic() - lp.started >= 0.65


def test_exam_recorder_copies_a_stream_into_playable_pieces(tmp_path, monkeypatch):
    import shutil as _sh, subprocess as _sp, time as _t
    if not _sh.which("ffmpeg"):
        import pytest; pytest.skip("ffmpeg not installed")
    from app.proctor import recording
    src = tmp_path / "cam.mp4"   # a 6 s test video stands in for the camera stream
    _sp.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "6",
             "-c:v", "libx264", "-g", "10", str(src)], check=True)
    monkeypatch.setattr(recording, "recordings_dir", lambda: tmp_path / "rec")
    monkeypatch.setattr(recording, "_stream_url", lambda s: str(src))
    r = recording.ExamRecorder(99, "rtsp://cam", min_free_gb=0.001).start()
    _t.sleep(4); r.stop()
    files = recording.list_recordings(99)
    assert files and files[0]["name"].startswith("exam_99_")
    probe = _sp.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                     str(recording.exam_dir(99) / files[0]["name"])], capture_output=True, text=True)
    assert float(probe.stdout.strip() or 0) > 1.0  # a piece that plays
    old = recording.exam_dir(98); old.mkdir(parents=True); (old / "x.mp4").write_bytes(b"0" * 2048)
    import os as _os; _os.utime(old / "x.mp4", (0, 0))
    assert recording.purge_old_recordings(90) == 1 and recording.exam_dir(99).exists()



def test_paper_exam_student_turned_to_a_neighbour_all_along_is_seen_against_the_class():
    # room 403, 15 Dec: the class faced -35 deg, one student sat at -70 deg (towards his neighbour) the whole exam
    eng = engine()
    frames = [[person(1, 100, yaw=-35), person(2, 300, yaw=-36), person(3, 500, yaw=-70), person(4, 700, yaw=-34)]] * 60
    out, _ = run(eng, frames)
    assert [c.track_id for c in out if c.type.startswith("gaze_aside")] == [3]



def test_a_seated_student_with_a_tall_box_is_not_standing():
    # room 403: a student near the corner camera sits with a box 2.2x taller than wide (legs under the desk)
    eng = engine()
    out = []
    for i in range(120):
        out += eng.update(FrameObservation(i * 0.5, 1920, 1080, [_box_person(1, (969, 293 + (i % 3), 1131, 657))]))[0]
    assert not [c for c in out if c.type == "stood_up"]


def test_schedule_timing_once_weekly_grace_and_exam_after():
    from datetime import datetime
    from types import SimpleNamespace as NS
    from app.agents.scheduler import due, next_start
    once = NS(start_local=datetime(2026, 12, 16, 9, 0), minutes=90, weekdays="", last_run_date=None)
    assert due(once, datetime(2026, 12, 16, 8, 59)) is None
    assert due(once, datetime(2026, 12, 16, 9, 0)) == datetime(2026, 12, 16, 9, 0)
    assert due(once, datetime(2026, 12, 16, 9, 7)) is not None          # missed by a few minutes: still started
    assert due(once, datetime(2026, 12, 16, 9, 30)) is None             # too late to start it now
    assert due(once, datetime(2026, 12, 17, 9, 0)) is None              # a one-off
    weekly = NS(start_local=datetime(2026, 12, 14, 10, 0), minutes=60, weekdays="0,2", last_run_date=None)  # Mon, Wed
    assert due(weekly, datetime(2026, 12, 16, 10, 1)) is not None       # Wednesday
    assert due(weekly, datetime(2026, 12, 17, 10, 1)) is None           # Thursday
    weekly.last_run_date = "2026-12-16"
    assert due(weekly, datetime(2026, 12, 16, 10, 2)) is None           # already started today
    assert next_start(weekly, datetime(2026, 12, 16, 12, 0)) == datetime(2026, 12, 21, 10, 0)


def test_exam_right_after_a_class_starts_when_the_class_ends(client):
    h = {"X-API-Key": "test-key"}
    room = client.get("/api/classrooms", headers=h).json()
    rid = room[0]["id"] if room else client.post("/api/classrooms", json={"name": "Room T"}, headers=h).json()["id"]
    c = client.post("/api/schedule", json={"classroom_id": rid, "kind": "class", "title": "Algebra", "start_local": "2026-12-16T09:00",
                                           "minutes": 80, "weekdays": [0, 2]}, headers=h).json()
    assert c["repeat"] == "Mon, Wed" and c["end_time"] == "10:20"
    e = client.post(f"/api/schedule/{c['id']}/exam-after?minutes=45", headers=h).json()
    assert e["kind"] == "exam" and e["time"] == "10:20" and e["end_time"] == "11:05" and e["repeat"] == "Mon, Wed"
    assert client.delete(f"/api/schedule/{e['id']}", headers=h).status_code == 204


def test_offline_lesson_notes_pick_informative_sentences_and_questions():
    from app.agents.activity.notes import _drop_repeats, offline_notes, speech_stats
    segs = [{"start": i * 5.0, "end": i * 5.0 + 4, "text": t} for i, t in enumerate([
        "Сегодня мы изучаем квадратные уравнения и дискриминант.",
        "Дискриминант равен b в квадрате минус четыре a c.",
        "Если дискриминант больше нуля, уравнение имеет два корня.",
        "Кто может решить уравнение x в квадрате минус пять x плюс шесть?",
        "Субтитры сделал DimaTorzok",
        "Спасибо.", "Спасибо.", "Спасибо.", "Спасибо.",
        "Домашнее задание: решите уравнения из параграфа семь, дискриминант обязательно.",
    ])]
    clean = _drop_repeats(segs)
    assert not any("Субтитры" in s["text"] for s in clean) and sum(s["text"] == "Спасибо." for s in clean) <= 2
    notes = offline_notes(clean)
    assert "дискриминант" in notes["topics"]
    assert any("Кто может решить" in q for q in notes["questions_asked"])
    st = speech_stats(clean, 60.0)
    assert st["audio_min"] == 1.0 and 0 < st["speech_share"] <= 1


def test_neighbours_talking_in_turns_are_caught():
    """15 Dec, room 403: one turned hard to her neighbour, then the neighbour answered with a small turn back."""
    eng = engine()
    calm = [[person(1, 100), person(2, 230), person(3, 600), person(4, 900)]] * 30
    a_turns = [[person(1, 100), person(2, 230, yaw=-65), person(3, 600), person(4, 900)]] * 10   # 2 turns to 1
    b_turns = [[person(1, 100, yaw=14), person(2, 230), person(3, 600), person(4, 900)]] * 10    # 1 answers a little
    out, _ = run(eng, calm + a_turns + b_turns + a_turns)
    talk = [c for c in out if c.type == "talking"]
    assert talk and "in turns" in talk[0].description and set([talk[0].track_id] + talk[0].also) == {1, 2}


def test_a_short_glance_each_way_is_not_talking():
    eng = engine()
    calm = [[person(1, 100), person(2, 230), person(3, 600)]] * 30
    glance = [[person(1, 100), person(2, 230, yaw=-60), person(3, 600)]] * 2
    back = [[person(1, 100, yaw=15), person(2, 230), person(3, 600)]] * 2
    out, _ = run(eng, calm + glance + calm[:10] + back + calm)
    assert not [c for c in out if c.type == "talking"]


def test_student_standing_from_the_start_among_seated_ones():
    """No seat was ever learned (standing when the exam began): compared with the row sitting beside her."""
    def stand(x):
        p = person(9, x)
        p.box = (x, 0, x + 100, 420)  # twice as tall as the seated students, head far above theirs
        return p
    assert not [c for c in run(engine(), [[person(1, 100), person(2, 230), stand(400)]] * 20)[0] if c.type == "stood_up"]  # off by default
    eng = engine(standing_without_seat=True)
    out, _ = run(eng, [[person(1, 100), person(2, 230), stand(400)]] * 20)  # 5 s old track + 3 s standing
    st = [c for c in out if c.type == "stood_up"]
    assert len(st) == 1 and st[0].track_id == 9 and "others sit" in st[0].description
    eng = engine()  # the same three seated: nothing
    assert not [c for c in run(eng, [[person(1, 100), person(2, 230), person(9, 400)]] * 10)[0] if c.type == "stood_up"]


def test_a_student_inside_the_mentor_area_can_be_made_a_student_again():
    eng = engine()
    eng.ignore_zones = [(0.0, 0.0, 0.5, 1.0)]  # left half of the picture is the mentor area
    obs = FrameObservation(0.0, 1280, 720, [person(1, 100), person(2, 900)])
    kept, staff = eng.split_staff(obs)
    assert [p.track_id for p in staff] == [1]
    eng.unmark_staff(1)
    kept, staff = eng.split_staff(FrameObservation(0.5, 1280, 720, [person(1, 100), person(2, 900)]))
    assert not staff and {p.track_id for p in kept.persons} == {1, 2}
    eng.mark_staff(1)
    assert [p.track_id for p in eng.split_staff(FrameObservation(1.0, 1280, 720, [person(1, 100)]))[1]] == [1]
