"""Turns a camera frame into anonymous observations shared by the activity and exam agents.

    frame -> people + phones (YOLOX) -> faces + head pose (SCRFD + 3D landmarks, NO recognition)
          -> optional body keypoints (RTMPose) -> tracker -> FrameObservation

No embeddings are computed here: these agents describe what is visible, never who it is.
"""
from __future__ import annotations

import dataclasses

from dataclasses import dataclass, field
from threading import Lock

import numpy as np

from app.vision.detector import Detection, ObjectDetector
from app.vision.engine import DetectedFace, FaceEngine
from app.vision.pose import PoseEstimator, hand_raised, hands_hidden, head_bow, is_standing, photo_pose, wrists
from app.vision.tracker import ByteTracker, IoUTracker

Box = tuple[float, float, float, float]


@dataclass
class PersonObs:
    track_id: int
    box: Box
    det_score: float
    face_box: Box | None = None
    pitch: float | None = None  # degrees, negative = looking down
    yaw: float | None = None  # degrees, sign = left/right from the camera's view
    phone: bool = False
    phone_score: float = 0.0
    hand_raised: bool | None = None  # None = not measured / uncertain
    standing: bool | None = None  # EXPERIMENTAL; None = not measured / uncertain
    embedding: "np.ndarray | None" = None  # only when the Observer was built with embed=True (exam proctoring)
    face_det_score: float = 0.0
    roll: float | None = None
    mouth: float | None = None  # mouth opening (inner-lip gap / mouth width); its variation over time = speaking
    kp: "np.ndarray | None" = None  # 17 body keypoints (x, y, score) when pose runs
    photo_pose: bool | None = None  # both hands raised together in front (photo of paper/screen)
    hands_hidden: bool | None = None  # both wrists out of sight under the desk

    @property
    def face_visible(self) -> bool:
        return self.face_box is not None

    @property
    def foot_point(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, self.box[3])

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


@dataclass
class FrameObservation:
    t: float  # seconds since the run started
    width: int
    height: int
    persons: list[PersonObs] = field(default_factory=list)
    phones: list[Detection] = field(default_factory=list)  # all visible phones, assigned or not
    pose_available: bool = False
    # EXPERIMENTAL movement events from the tracker: confirmed tracks that appeared at / vanished
    # from the image edge or a configured doorway zone during this sample.
    entered: list[int] = field(default_factory=list)
    exited: list[int] = field(default_factory=list)
    objects: list[Detection] = field(default_factory=list)  # laptops, books, monitors, mice, keyboards
    held_phones: list[tuple[int, Detection]] = field(default_factory=list)  # (track, phone) from the close-up hand scan
    scanned: list[int] = field(default_factory=list)  # tracks whose hands were scanned this sample
    second_look: list[tuple[int, Detection]] = field(default_factory=list)  # (track, phone) found by OWLv2
    tracks_active: int = 0
    tracks_created_total: int = 0

    def area_name(self, point: tuple[float, float]) -> str:
        """Plain description of where something is in the image (camera at the front)."""
        x, y = point[0] / max(1, self.width), point[1] / max(1, self.height)
        col = "left" if x < 1 / 3 else "centre" if x < 2 / 3 else "right"
        row = "back" if y < 0.45 else "middle" if y < 0.75 else "front"
        return f"{row} {col}" if col != "centre" else f"{row} centre"


def _inside(pt: tuple[float, float], box: Box, pad: float = 0.0) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return box[0] - pad * w <= pt[0] <= box[2] + pad * w and box[1] - pad * h <= pt[1] <= box[3] + pad * h


def phone_holders(phone: Detection, people: list[PersonObs]) -> list[tuple[float, PersonObs]]:
    """Who is holding this phone, best first, as (cost, person).

    Students sitting close have overlapping boxes, so 'nearest box centre' is often the neighbour.
    A held phone is horizontally inside the holder's body and below their face; cost counts the
    horizontal offset from the body's middle, plus penalties for being outside the box or above the face.
    """
    cx, cy = phone.center
    out = []
    for p in people:
        x1, y1, x2, y2 = p.box
        w, hgt = max(1.0, x2 - x1), max(1.0, y2 - y1)
        # on the desk right in front of a seated student (just below the box seen by a front camera)
        on_desk = x1 - 0.3 * w <= cx <= x2 + 0.3 * w and y2 < cy <= y2 + 0.6 * hgt
        if not _inside((cx, cy), p.box, pad=0.15) and not on_desk:
            continue
        cost = abs(cx - (x1 + x2) / 2) / w
        if not _inside((cx, cy), p.box):
            cost += 0.5
        if p.face_box is not None:
            fx = (p.face_box[0] + p.face_box[2]) / 2
            fw = max(1.0, p.face_box[2] - p.face_box[0])
            if cy < p.face_box[1]:
                cost += 0.3  # a phone above someone's head is rarely theirs
            else:  # the holder's face is right above the phone, within a few face widths
                dx, dy = abs(cx - fx) / fw, (cy - p.face_box[3]) / fw
                cost += 0.25 * min(dx, 4.0) - (0.3 if dx <= 2.5 and 0 <= dy <= 6 else 0.0)
        else:
            cost += 0.15  # no face: a loose box (bag, chair) is a worse owner than a person with a face
        out.append((cost, p))
    return sorted(out, key=lambda c: c[0])


def person_near_phone(phone: Detection, people: list[PersonObs]) -> PersonObs | None:
    h = phone_holders(phone, people)
    return h[0][1] if h else None


def near_edge_or_zone(box: Box, w: int, h: int, zones: list[tuple[float, float, float, float]],
                      margin: float = 0.04) -> bool:
    """Is the box touching the image border, or is its foot point inside a doorway zone?"""
    x1, y1, x2, y2 = box
    if x1 <= margin * w or x2 >= (1 - margin) * w or y1 <= margin * h or y2 >= (1 - margin) * h:
        return True
    fx, fy = (x1 + x2) / 2 / w, y2 / h
    return any(zx1 <= fx <= zx2 and zy1 <= fy <= zy2 for zx1, zy1, zx2, zy2 in zones)


class Observer:
    def __init__(self, detector: ObjectDetector, faces: FaceEngine, pose: PoseEstimator | None = None,
                 tracker: ByteTracker | IoUTracker | None = None,
                 door_zones: list[tuple[float, float, float, float]] | None = None, warmup_s: float = 20.0,
                 embed: bool = False, phone_scan: int = 0, second_look=None) -> None:
        self.second_look = second_look  # OWLv2 check of suspicious students' desks (background thread)
        self.embed = embed  # exam proctoring: compute face embeddings to name people (roster only)
        # Close-up phone scan: each sample, look at the hands-and-lap area of this many people (in turn) at a
        # zoom where a phone held in the hands is big enough to see. 0 = off.
        self.phone_scan = phone_scan
        self._scan_pos = 0
        self.detector = detector
        self.faces = faces
        self.pose = pose
        self.tracker = tracker or ByteTracker()
        self.door_zones = door_zones or []
        self.warmup_s = warmup_s  # people already in the room at the start did not "enter"

    def _hand_check(self, phones, held, persons, keyboards, t):
        """Phones are judged by the hands. A 'phone' under one hand while the other hand is on the keyboard is
        the mouse being used; a 'phone' that sits on the same spot of the desk sample after sample is a desk
        object (mouse, charger) learned for this room; a real phone moves with the hands and gets lifted."""
        mem = self.__dict__.setdefault("_desk_objs", [])  # [box, first_t, last_t, hits]

        def wrists_near(box, pad):
            out = []
            for p in persons:
                if p.kp is None:
                    continue
                for wx, wy in wrists(p.kp):
                    if box[0] - pad <= wx <= box[2] + pad and box[1] - pad <= wy <= box[3] + pad:
                        out.append(p)
            return out

        def on_keyboard(p):
            return p.kp is not None and any(any(k.box[0] <= wx <= k.box[2] and k.box[1] - 10 <= wy <= k.box[3] + 10
                                                for k in keyboards) for wx, wy in wrists(p.kp))

        def learned_static(ph):
            for m in mem:
                if _overlap(ph.box, m[0]) > 0.5 or _overlap(m[0], ph.box) > 0.5:
                    m[2], m[3] = t, m[3] + 1
                    m[0] = tuple(0.8 * a + 0.2 * b for a, b in zip(m[0], ph.box))
                    return t - m[1] >= 15 and m[3] >= 10  # same spot for 15 s+ and 10+ sightings
            mem.append([ph.box, t, t, 1])
            return False

        def judge(ph):
            size = max(ph.box[2] - ph.box[0], ph.box[3] - ph.box[1])
            hands = wrists_near(ph.box, 1.2 * size + 6)
            if hands and any(on_keyboard(p) for p in hands):
                return False  # one hand on it, the other on the keyboard: a mouse in use
            static = learned_static(ph)
            if static and not hands:
                return False  # lies still on the desk where it always lies: a desk object
            return True

        phones = [ph for ph in phones if judge(ph)]
        found, scanned = held
        found = [(tid, ph) for tid, ph in found if judge(ph)]
        mem[:] = [m for m in mem if t - m[2] <= 90][-200:]
        return phones, (found, scanned)

    def _scan_hands(self, frame: np.ndarray, persons: list[PersonObs], aux, keyboards):
        """Follow the hands: a square crop centred on each student's wrists, zoomed by the detector (~3x),
        so a phone held in the hands is big enough to see. No visible wrists: the lap area below the elbows.
        Priority: hands together (holding something) or head down, then whoever waited longest."""
        if not persons:
            return [], []
        base = getattr(self.detector, "base", self.detector)
        h, w = frame.shape[:2]
        now = self._scan_clock = getattr(self, "_scan_clock", 0) + 1
        last = self.__dict__.setdefault("_last_scan", {})

        def hands_of(p):
            if p.kp is None:
                return None, None
            ws = wrists(p.kp, 0.25)
            ls, rs = p.kp[5], p.kp[6]
            sw = float(np.hypot(*(ls[:2] - rs[:2]))) if ls[2] >= 0.3 and rs[2] >= 0.3 else 0.35 * (p.box[2] - p.box[0])
            return ws, max(sw, 12.0)

        def urgency(p):
            ws, sw = hands_of(p)
            together = ws is not None and len(ws) == 2 and np.hypot(ws[0][0] - ws[1][0], ws[0][1] - ws[1][1]) <= 1.2 * sw
            hb = head_bow(p.kp) if p.kp is not None else None
            down = (p.pitch is not None and p.pitch < -25) or p.hands_hidden is True or (hb is not None and hb[0] <= 0.1)
            return (now - last.get(p.track_id, -100)) + (8 if together else 0) + (6 if down else 0)

        k = min(self.phone_scan, len(persons))
        picks = sorted(persons, key=urgency, reverse=True)[:k]
        for p in picks:
            last[p.track_id] = now
        if len(last) > 400:
            for tid in sorted(last, key=last.get)[:200]:
                last.pop(tid, None)

        found, scanned = [], []
        for p in picks:
            x1, y1, x2, y2 = p.box
            bw, bh = x2 - x1, y2 - y1
            if bh < 50:
                continue
            ws, sw = hands_of(p)
            if ws:
                cx = sum(x for x, _ in ws) / len(ws)
                cy = sum(y for _, y in ws) / len(ws)
                spread = max((abs(ws[0][0] - ws[-1][0]), abs(ws[0][1] - ws[-1][1])))
                # centred on the hands, but not too tight: the detector needs some context around a phone
                # (measured: 120 px crop -> nothing, 180 px -> 0.37, 260 px -> 0.54 for the same phone)
                half = max(130.0, 1.5 * sw, 0.6 * spread + sw)
                # two zoom levels: one level alone misses half-covered phones (measured 0.48 / nothing / 0.45)
                boxes = [(cx - half, cy - half, cx + half, cy + half),
                         (cx - 1.4 * half, cy - 1.4 * half, cx + 1.4 * half, cy + 1.4 * half)]
            else:  # hands not visible: the lap area under the elbows
                boxes = [(x1 - 0.05 * bw, y1 + 0.35 * bh, x2 + 0.05 * bw, y2)]
            dets_all = []
            for box in boxes:
                cx1, cy1 = int(max(0, box[0])), int(max(0, box[1]))
                cx2, cy2 = int(min(w, box[2])), int(min(h, box[3]))
                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                try:
                    dets_all.append((base.detect(crop), cx1, cy1))
                except Exception:
                    continue
            if not dets_all:
                continue
            scanned.append(p.track_id)
            cands: list[tuple[Detection, int, int]] = []  # (phone, zoom level, owner)
            for zi, (dets, cx1, cy1) in enumerate(dets_all):
                for full, owner in self._judge_crop(dets, cx1, cy1, p, ws, persons, aux, keyboards):
                    cands.append((full, zi, owner))
            for full, zi, owner in cands:
                agree = any(z != zi and _overlap(full.box, f.box) > 0.3 and f.score >= 0.45 for f, z, _ in cands) and full.score >= 0.45
                if not self._is_phone(full, agree, next((q for q in persons if q.track_id == owner), p)):
                    continue
                dup = next((i for i, (_, f) in enumerate(found) if _overlap(full.box, f.box) > 0.4), None)
                if dup is None:
                    found.append((owner, full))
                elif full.score > found[dup][1].score:
                    found[dup] = (owner, full)
        return found, scanned

    @staticmethod
    def _is_phone(ph: Detection, agree: bool, holder: PersonObs) -> bool:
        """A pen in a writing hand looks like a phone once zoomed (seen at 0.46-0.62 in the demo). Measured on
        real cases: pens/hands were 8-20 px boxes at 0.32-0.55 seen at one zoom level; real phones 26-69 px,
        0.37-0.90. Keep a sighting if it is strong, or seen at both zoom levels, or phone-sized and the holder
        (face clearly visible) is looking down at it."""
        bw, bh = ph.box[2] - ph.box[0], ph.box[3] - ph.box[1]
        long_, short = max(bw, bh), max(1.0, min(bw, bh))
        if long_ < 22 or long_ / short > 3.0:
            return False  # pen-sized or a thin strip, whatever the score (a pen once scored 0.62)
        if ph.score >= 0.56 or agree:
            return True
        face_ok = holder.face_box is not None and holder.face_box[2] - holder.face_box[0] >= 35
        looking_down = holder.pitch is not None and holder.pitch <= -20
        return ph.score >= 0.35 and long_ >= 24 and face_ok and looking_down

    def _judge_crop(self, dets, cx1, cy1, p, ws, persons, aux, keyboards):
        """Phones found in one hand crop: map back to the frame, keep the ones at a hand, de-duplicate."""
        out = []
        caux = [d for d in dets if d.label in ("mouse", "remote")]
        ckbd = [d for d in dets if d.label == "keyboard"]
        for d in dets:
            if d.label != "cell_phone" or _looks_like_mouse(d, caux, ckbd):
                continue
            bx = (d.box[0] + cx1, d.box[1] + cy1, d.box[2] + cx1, d.box[3] + cy1)
            full = Detection("cell_phone", d.score, bx)
            if _looks_like_mouse(full, aux, keyboards):
                continue
            if ws:  # with visible hands, a phone must be at a hand
                size = max(bx[2] - bx[0], bx[3] - bx[1])
                if not any(bx[0] - 1.5 * size <= wx <= bx[2] + 1.5 * size and bx[1] - 1.5 * size <= wy <= bx[3] + 1.5 * size
                           for wx, wy in ws):
                    continue
                owner_p = p
            else:
                h_ = phone_holders(full, persons)
                owner_p = h_[0][1] if h_ else p
                if not _inside(full.center, owner_p.box, pad=0.03):
                    continue
            out.append((full, owner_p.track_id))
        return out

    def observe(self, frame: np.ndarray, t: float) -> FrameObservation:
        h, w = frame.shape[:2]
        dets = self.detector.detect(frame)
        people = merge_body_parts([d for d in dets if d.label == "person"])
        phones, calculators = self._split_calculators(frame, [d for d in dets if d.label == "cell_phone"])
        faces: list[DetectedFace] = self.faces.detect(frame, embed=self.embed, pose=True)

        # Faces: assign each to the smallest person box whose upper 60% contains its centre.
        # A face with no person box (occluded body) becomes a person of its own.
        boxes: list[Box] = [d.box for d in people]
        scores = [d.score for d in people]
        face_of: dict[int, DetectedFace] = {}
        for f in sorted(faces, key=lambda f: -f.det_score):
            cands = [i for i, b in enumerate(boxes) if i not in face_of
                     and _inside(f.center, (b[0], b[1], b[2], b[1] + 0.6 * (b[3] - b[1])))]
            if cands:
                # nearest expected head position (top-centre of the body box); with neighbours overlapping,
                # "smallest box" could give one student's face to the person beside them
                def head_dist(i, f=f):
                    b = boxes[i]
                    bw, bh = b[2] - b[0], b[3] - b[1]
                    return (((f.center[0] - (b[0] + b[2]) / 2) / max(1.0, bw)) ** 2
                            + ((f.center[1] - (b[1] + 0.18 * bh)) / max(1.0, bh)) ** 2)
                face_of[min(cands, key=head_dist)] = f
            else:
                fw = f.width
                fb = (f.bbox[0] - fw, f.bbox[1] - 0.3 * fw, f.bbox[2] + fw, f.bbox[3] + 3 * fw)
                boxes.append((max(0, fb[0]), max(0, fb[1]), min(w, fb[2]), min(h, fb[3])))
                scores.append(f.det_score)
                face_of[len(boxes) - 1] = f

        entered: list[int] = []
        exited: list[int] = []
        if isinstance(self.tracker, ByteTracker):
            known = {tr.id for tr in self.tracker.active()}
            ids = self.tracker.update(boxes, scores, t)
            for tr in self.tracker.active():
                if tr.id not in known and t - 0.0 >= self.warmup_s and tr.first_seen >= self.warmup_s \
                        and near_edge_or_zone(tr.birth_box or tr.box, w, h, self.door_zones):
                    entered.append(tr.id)
            for tr in self.tracker.removed:
                if near_edge_or_zone(tr.box, w, h, self.door_zones):
                    exited.append(tr.id)
        else:
            ids = self.tracker.update(boxes)
        persons = []
        for i, (b, tid) in enumerate(zip(boxes, ids)):
            if tid is None:  # tentative track or unmatched low-confidence detection
                continue
            p = PersonObs(tid, b, scores[i])
            f = face_of.get(i)
            if f is not None:
                p.face_box = tuple(float(v) for v in f.bbox)
                p.face_det_score = f.det_score
                p.embedding = f.embedding
                p.mouth = mouth_ratio(f.lmk68) if (f.lmk68 is not None and f.width >= 36) else None
                if f.pose is not None:
                    p.pitch, p.yaw, p.roll = f.pose[0], f.pose[1], f.pose[2]
            persons.append(p)

        # A "phone" lying on a detected mouse or remote is that object; a weak "phone" right beside a keyboard on
        # the desk is almost always the mouse.
        aux = [d for d in dets if d.label in ("mouse", "remote")]
        keyboards = [d for d in dets if d.label == "keyboard"]
        phones = [ph for ph in phones if not _looks_like_mouse(ph, aux, keyboards)]

        # Phones: to the person whose (slightly enlarged) box contains it; nearest if several.
        for ph in phones:
            p = person_near_phone(ph, persons)
            if p is not None:
                p.phone, p.phone_score = True, max(p.phone_score, ph.score)

        pose_ok = False
        if self.pose is not None and persons:
            try:
                kps = self.pose.estimate(frame, [p.box for p in persons])
                for p, kp in zip(persons, kps):
                    p.hand_raised = hand_raised(kp)
                    p.standing = is_standing(kp)
                    p.kp = kp
                    p.photo_pose = photo_pose(kp)
                    p.hands_hidden = hands_hidden(kp)
                pose_ok = True
            except Exception:  # pose is optional; never break the frame
                pose_ok = False
        if isinstance(self.tracker, ByteTracker):
            # every track is a person only once a face, or a clear head over two clear shoulders, was seen twice
            # (15 Dec, room 403: a bag on a chair by the door was a confident "person", then "talking");
            # until then it is left out: no box, no events
            unproven = {tr.id: tr for tr in self.tracker.active() if not tr.verified}
            if unproven:
                for p in persons:
                    tr = unproven.get(p.track_id)
                    if tr is not None and looks_human(p):
                        tr.proof = getattr(tr, "proof", 0) + 1
                        if tr.proof >= 2:
                            tr.verified = True
                persons = [p for p in persons if p.track_id not in unproven or unproven[p.track_id].verified]
        # follow the hands: zoom on each student's wrists (pose first, so we know where the hands are)
        held = self._scan_hands(frame, persons, aux, keyboards) if self.phone_scan else ([], [])
        if held[0]:  # the close-up hand scan finds "phones" on its own: a calculator is not one there either
            kept, more = self._split_calculators(frame, [d for _, d in held[0]])
            calculators += [Detection("calculator", d.score, d.box) for d in more]
            held = ([(tid, d) for tid, d in held[0] if not any(d.box == c.box for c in more)], held[1])
        if pose_ok:
            phones, held = self._hand_check(phones, held, persons, keyboards, t)
            for p in persons:  # re-derive the per-person phone flag after the hand check
                p.phone = any(person_near_phone(ph, persons) is p for ph in phones) or any(tid == p.track_id for tid, _ in held[0])
                if not p.phone:
                    p.phone_score = 0.0
        obs = FrameObservation(t, w, h, persons, phones, pose_ok, entered, exited)
        obs.objects = [d for d in dets if d.label in ("laptop", "book", "tv", "mouse", "keyboard")] + calculators
        obs.held_phones, obs.scanned = held
        if self.second_look is not None:
            self._second_look(frame, obs, t)
        for tid, _ in obs.held_phones:
            for p in persons:
                if p.track_id == tid:
                    p.phone, p.phone_score = True, max(p.phone_score, _.score)
        if isinstance(self.tracker, ByteTracker):
            obs.tracks_active = len(self.tracker.active())
            obs.tracks_created_total = self.tracker.created
        return obs


    def _split_calculators(self, frame: np.ndarray, phones: list) -> tuple[list, list]:
        """The detector knows no calculator: it calls one a phone (15 Dec, room 403: every calculator on the desks
        of a calculus exam was a "phone"). A calculator's box is full of small key edges, a phone's is a smooth
        screen or case. Calculators lie still, so each desk spot remembers its sightings and goes by the majority."""
        votes = self.__dict__.setdefault("_calc_votes", {})
        keep, calcs = [], []
        for d in phones:
            cx, cy = d.center
            size = max(1.0, max(d.box[2] - d.box[0], d.box[3] - d.box[1]))
            key = (round(cx / size), round(cy / size))
            v = votes.setdefault(key, [0, 0])
            v[0] += keypad_like(frame, d.box)
            v[1] += 1
            if v[1] > 40:  # forget slowly: a phone may be put down where a calculator was
                v[0], v[1] = v[0] * 0.5, v[1] * 0.5
            if (v[0] / v[1]) >= 0.5:
                calcs.append(Detection("calculator", d.score, d.box))
            else:
                keep.append(d)
        return keep, calcs

    def _second_look(self, frame: np.ndarray, obs: FrameObservation, t: float) -> None:
        """Collect OWLv2 answers that arrived, then send at most one suspicious student's desk to it."""
        live = {p.track_id: p for p in obs.persons}
        got = set()
        for tid, score, box, _t0 in self.second_look.take():
            ph = Detection("cell_phone", score, box)
            if keypad_like(frame, box):
                continue  # OWLv2 also calls a calculator a phone at times
            # the desk crop also shows the neighbours' desks: the phone goes to whoever it belongs to
            # (same owner rule as every other phone), not to the student whose crop it came from
            holders = phone_holders(ph, obs.persons)
            if not holders:
                continue
            owner = holders[0][1]
            if owner.track_id in got:
                continue
            got.add(owner.track_id)
            obs.second_look.append((owner.track_id, ph))
            owner.phone, owner.phone_score = True, max(owner.phone_score, score)
        h, w = frame.shape[:2]
        have = {tid for tid, _ in obs.held_phones}

        def suspicious(p):
            if p.standing is True or p.track_id in have or p.box[3] - p.box[1] < 50:
                return 0
            hb = head_bow(p.kp) if p.kp is not None else None
            s = 0
            if hb is not None and hb[0] <= 0.1:
                s += 2  # head bowed onto the desk
            if p.pitch is not None and p.pitch <= -30:
                s += 1
            if p.hands_hidden is True:
                s += 2
            if p.face_box is None and hb is not None:
                s += 1  # face hidden while the body is seen
            if hands_at_head(p) or covered(p):
                s += 2  # head down, hands up at the head / face covered: a phone hidden in the hands
            return s

        seen = self.__dict__.setdefault("_face_seen", {})  # track -> last time its face was clearly visible
        for p in obs.persons:
            if p.face_box is not None and p.face_box[2] - p.face_box[0] >= 28:
                seen[p.track_id] = t

        def covered(p):
            last_face = seen.get(p.track_id)
            return p.face_box is None and last_face is not None and 6 <= t - last_face <= 120

        cands = sorted(((suspicious(p), p) for p in obs.persons), key=lambda x: -x[0])
        for s, p in cands:
            if s < 2 or not self.second_look.want(p.track_id, t):
                continue
            x1, y1, x2, y2 = p.box
            bw, bh = x2 - x1, y2 - y1
            # the desk in front and the lap: below the shoulders, a bit wider than the body; with the hands at
            # the head, from the top of the head down
            top = y1 - 0.05 * bh if (hands_at_head(p) or covered(p)) else y1 + 0.15 * bh
            cx1, cy1 = int(max(0, x1 - 0.35 * bw)), int(max(0, top))
            cx2, cy2 = int(min(w, x2 + 0.35 * bw)), int(min(h, y2 + 0.45 * bh))
            if cx2 - cx1 < 32 or cy2 - cy1 < 32:
                continue
            hands = wrists(p.kp, 0.2) if p.kp is not None else []
            self.second_look.submit(p.track_id, frame[cy1:cy2, cx1:cx2], (cx1, cy1), hands, t)
            break


def hands_at_head(p: PersonObs, own_pitch: float | None = None, class_bow: float | None = None) -> bool:
    """Head down and a hand up at the head or face, the other not writing: a hand within 0.9 shoulder widths of
    the head and level with it. 'Down' = pitched 15 deg below the student's own usual angle (or 30 deg), or the face hidden, or the head
    lower than the class's usual height above the shoulders."""
    if p.kp is None:
        return False
    b = head_bow(p.kp)
    if b is None:
        return False
    bow, hx, hy, sw = b
    ws = wrists(p.kp, 0.2)
    # at the head = level with it or above (a writer's hand on the paper is 0.5-0.8 shoulder widths below the
    # bowed head, demo video); a hand down on the paper means the student is writing
    near = [w for w in ws if ((w[0] - hx) ** 2 + (w[1] - hy) ** 2) ** 0.5 <= 0.9 * sw and w[1] - hy <= 0.25 * sw]
    if not near or any(w[1] - hy >= 0.45 * sw for w in ws):
        return False
    if p.pitch is not None:
        down = p.pitch <= -30 or (own_pitch is not None and p.pitch - own_pitch <= -15)
    else:
        down = True  # face hidden (by the hood, the hands or the bowed head) with the hands up there
    if class_bow is not None and bow <= class_bow - 0.25:
        down = True
    return down


def mouth_ratio(lm) -> float | None:
    """Inner-lip opening over mouth width from 68 face landmarks (dlib order)."""
    try:
        import numpy as _np
        lm = _np.asarray(lm)
        width = float(_np.linalg.norm(lm[64] - lm[60]))
        if width < 3:
            return None
        gap = (float(_np.linalg.norm(lm[61] - lm[67])) + float(_np.linalg.norm(lm[62] - lm[66]))
               + float(_np.linalg.norm(lm[63] - lm[65]))) / 3
        return gap / width
    except (IndexError, ValueError, TypeError):
        return None


def keypad_like(frame: np.ndarray, box) -> bool:
    """Many small key edges inside the box: a calculator, not a phone. Measured on 69 detector boxes from
    rooms 403/404: calculators 0.19-0.35 edge density, phones (screen or case, flat or in hand) 0.10-0.18."""
    import cv2
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < 12 or h < 12:
        return False
    g = frame[max(0, y1 + h // 10):y2 - h // 10, max(0, x1 + w // 10):x2 - w // 10]
    if g.size == 0:
        return False
    g = cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), (64, 64))
    edges = cv2.Canny(g, 60, 150).mean() / 255
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, -8)
    _, _, st, _ = cv2.connectedComponentsWithStats(th)
    keys = sum(1 for x in st[1:] if 4 <= x[4] <= 120)
    return edges >= 0.19 and keys >= 15


def looks_human(p) -> bool:
    """A face, or a head point over two shoulders that are all clearly found and fit the box (a bag's
    pose has weak, scattered points)."""
    if p.face_box is not None:
        return True
    kp = p.kp
    if kp is None or kp[5, 2] < 0.4 or kp[6, 2] < 0.4 or max(kp[i, 2] for i in (0, 1, 2)) < 0.35:
        return False
    sw = float(np.hypot(*(kp[5, :2] - kp[6, :2])))
    bw = p.box[2] - p.box[0]
    return 0.2 * bw <= sw <= 1.2 * bw


def upper_body_of(a: Box, b: Box) -> bool:
    """Box a is the upper body of the person in box b: its centre is over b, it starts near b's top and
    ends above b's middle (arms reaching over the desk may stick out to the side)."""
    bh = b[3] - b[1]
    cx = (a[0] + a[2]) / 2
    return (_overlap(a, b) >= 0.45 and b[0] <= cx <= b[2] and abs(a[1] - b[1]) <= 0.12 * bh
            and a[3] <= b[1] + 0.6 * bh)


def lower_part_of(a: Box, b: Box) -> bool:
    """Box a is the legs or shoes of the person in box b (15 Dec: a student's feet under the desk were a
    second "student"): small, centred under b, in b's lower part, ending near b's bottom."""
    bh, ah = b[3] - b[1], a[3] - a[1]
    cx = (a[0] + a[2]) / 2
    return (_overlap(a, b) >= 0.5 and b[0] <= cx <= b[2] and a[1] >= b[1] + 0.45 * bh
            and abs(a[3] - b[3]) <= 0.2 * bh and (a[2] - a[0]) * ah <= 0.5 * (b[2] - b[0]) * bh)


def merge_body_parts(people: list) -> list:
    """One student, one box. A student bent over the desk is often found twice: the whole body and the
    upper body alone. Drop a box that lies mostly inside a bigger one and is its upper part; a student
    sitting behind someone starts clearly higher in the picture, so they are kept."""
    keep = sorted(people, key=lambda d: -(d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
    out: list = []
    for d in keep:
        a = d.box
        ah = a[3] - a[1]
        part_of = None
        for big in out:
            b = big.box
            bh = b[3] - b[1]
            if (upper_body_of(a, b) and (a[2] - a[0]) * ah <= 0.75 * (b[2] - b[0]) * bh) or lower_part_of(a, b):
                part_of = big
                break
        if part_of is None:
            out.append(d)
        elif d.score > part_of.score:  # the body is surely there: keep the stronger confidence
            out[out.index(part_of)] = dataclasses.replace(part_of, score=d.score)
    return out


def _overlap(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def _looks_like_mouse(ph: Detection, aux: list[Detection], keyboards: list[Detection]) -> bool:
    """A mouse lying beside a keyboard looks exactly like a phone to the detector, even at 0.8 confidence
    (seen in Lab 1 on 11 Dec). So position decides, whatever the score: on a detected mouse or remote, or on
    the desk in the keyboard's band, it is the mouse. A phone in the hands is lower (lap) or raised above it."""
    if any(_overlap(ph.box, m.box) > 0.3 for m in aux):
        return True
    cx, cy = ph.center
    for k in keyboards:
        kw, kh = k.box[2] - k.box[0], k.box[3] - k.box[1]
        if k.box[0] - 1.0 * kw <= cx <= k.box[2] + 1.0 * kw and k.box[1] - 0.6 * kh <= cy <= k.box[3] + 0.6 * kh:
            return True
    return False


def build_observer(*, include_body_pose: bool = True, phone_detail: bool = False, embed: bool = False,
                   hand_scan: bool = False) -> Observer:
    """Observer with the configured real models (shared, loaded once)."""
    from app.config import get_settings
    from app.vision.detector import TiledDetector, YoloxDetector, build_detector, ensure_model
    from app.vision.engine import get_face_engine
    from app.vision.pose import build_pose_estimator

    s = get_settings()
    global _shared_yolox, _shared_pose, _pose_initialized
    with _detector_lock:
        if _shared_yolox is None:
            _shared_yolox = YoloxDetector(ensure_model(s.model_dir, s.yolox_model))
        base = _shared_yolox
    detector = (TiledDetector(base, check_phone_class=True) if phone_detail
                else build_detector(base, s.detector_tiles))
    pose = None
    if include_body_pose:
        with _pose_lock:
            if not _pose_initialized:
                _shared_pose = build_pose_estimator(s.pose_backend, s.model_dir)
                _pose_initialized = True
            pose = _shared_pose
    look = None
    if hand_scan and s.exam_second_look:
        from app.vision.second_look import SecondLook
        global _shared_look
        with _detector_lock:
            if _shared_look is None:
                _shared_look = SecondLook(s.owl_model_dir, threshold=s.owl_threshold)
            look = _shared_look if _shared_look.available else None
    return Observer(detector, get_face_engine(), pose, embed=embed, second_look=look,
                    # exams always follow the hands; before 14 Dec this was tied to having a roster with photos,
                    # so exams without student photos never looked at the hands (room 404, exam 31)
                    phone_scan=s.exam_phone_scan if hand_scan or embed or phone_detail else 0)


_shared_yolox = None
_shared_pose = None
_pose_initialized = False
_shared_look = None
_detector_lock = Lock()
_pose_lock = Lock()
