"""ProctorEngine: one object per running exam.

    observation -> identities (who) -> rule events (phone, extra person, zone)
                                    -> gaze events (how long, towards whom)
                                    -> left-seat events
                                    -> per-person suspicion score and level

It never decides misconduct. It produces events with a clear plain-language description, a
severity and a score; a mentor confirms or dismisses each one.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, replace

import numpy as np

from app.agents.exam.rules import AlertCandidate, ExamRuleEngine, ExamRules
from app.proctor.gaze import GazeAnalyzer
from app.proctor.identity import IdentityBook
from app.proctor.policy import EVENT_TYPES, ProctorPolicy
from app.vision.observe import FrameObservation, phone_holders


def hand_below_desk(p) -> bool:
    """A hand out of sight under the desk: both hands hidden, or one wrist lost while the other is on the desk
    and the shoulders are clearly seen."""
    if getattr(p, "hands_hidden", None) is True:
        return True
    kp = getattr(p, "kp", None)
    if kp is None or float(min(kp[5][2], kp[6][2])) < 0.3:
        return False
    c1, c2 = float(kp[9][2]), float(kp[10][2])
    return min(c1, c2) < 0.15 and max(c1, c2) >= 0.4


def standing_in_row(p, persons) -> bool:
    """A person far taller than the students sitting at the same depth of the room, head well above theirs."""
    x1, y1, x2, y2 = p.box
    h, w = y2 - y1, x2 - x1
    row = [q for q in persons if q is not p and _overlap_frac(q.box, p.box) < 0.3  # not a part of the same person
           and abs(q.box[3] - y2) <= 0.3 * h and (q.box[3] - q.box[1]) <= 0.6 * h
           and abs((q.box[0] + q.box[2]) / 2 - (x1 + x2) / 2) <= 4 * w]
    if not row:
        return False
    if any(q is not p and (_overlap_frac(q.box, p.box) > 0.35 or _overlap_frac(p.box, q.box) > 0.35) for q in persons):
        return False  # two boxes on one seated student (upper body + whole body): not a standing person
    mh = statistics.median(q.box[3] - q.box[1] for q in row)
    return h >= 2.0 * mh and y1 < min(q.box[1] for q in row) - 0.5 * mh


def _overlap_frac(a, b) -> float:
    """Share of box a covered by box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


@dataclass
class _Ev:
    alert_id: int
    track_id: int | None
    student_id: int | None
    t: float
    w: float
    typ: str


class ProctorEngine:
    def __init__(self, rules: ExamRules, policy: ProctorPolicy, book: IdentityBook) -> None:
        self.rules, self.policy, self.book = rules, policy, book
        rules.interaction_enabled = False  # replaced by the talking rule below (it used camera-relative angles)
        self.rule_engine = ExamRuleEngine(rules)
        self.gaze = GazeAnalyzer(policy)
        self.events: list[_Ev] = []
        self.first_seen: dict[int, float] = {}  # track -> t
        self.last_seen: dict[int, float] = {}
        self._student_last: dict[int, float] = {}
        self._left_flagged: set[int] = set()
        self.dismissed: set[int] = set()
        self.now = 0.0
        from app.proctor.criteria import allowed_event_types
        self.blocked = allowed_event_types(policy.allowed or {})
        self.student_first: dict[int, float] = {}
        self._obj_streak: dict[tuple[int, str], float] = {}
        self._obj_last: dict[tuple[int, str], float] = {}
        self._unknown_flagged: set[int] = set()
        self._photo_hist: dict[str, list[float]] = {}
        self._photo_last: dict[str, float] = {}
        self._held: dict[int, list[tuple[float, float]]] = {}  # track -> [(t, score)] close-up phone sightings
        self._held_last: dict[int, float] = {}
        self._mouth: dict[int, list[tuple[float, float]]] = {}  # track -> [(t, mouth ratio)]
        self._talk_start: dict[tuple[int, int], float] = {}
        self._talk_last: dict[tuple[int, int], float] = {}
        self.now_flags: dict[int, dict[str, float]] = {}  # track -> {flag: until_t} for the live picture
        # check-in: before the exam begins every student on the list should be verified by face (or by the mentor)
        self.phase = "exam"  # "checkin" | "exam"
        self.begun_t: float | None = None
        self.verified: dict[int, tuple[str, float]] = {}  # student -> (face | seat | mentor, t)
        # the mentor is never tracked: an area of the picture, and people marked as the mentor (remembered by face)
        self.ignore_zones: list[tuple[float, float, float, float]] = []
        self.staff_tracks: set[int] = set()
        self.staff_embs: list[np.ndarray] = []
        self.staff_emb_of: dict[int, np.ndarray] = {}  # which picked mentor each face sample came from
        self.not_staff: set[int] = set()  # picked as "not the mentor": never staff, even inside the mentor area

    def reset_observations(self) -> None:
        self.rule_engine.reset_observations()
        self.gaze.reset()

    def name_of(self, track_id: int) -> str:
        return self.book.identity(track_id).label()

    # ------------------------------------------------------------------ mentor
    def _in_zone(self, x: float, y: float, w: int, h: int) -> bool:
        return any(z[0] <= x / w <= z[2] and z[1] <= y / h <= z[3] for z in self.ignore_zones)

    def split_staff(self, obs: FrameObservation) -> tuple[FrameObservation, list]:
        """Remove the mentor(s) from the observation: nothing about them is tracked, scored or raised."""
        staff, keep = [], []
        for p in obs.persons:
            if p.track_id in self.not_staff:
                keep.append(p)
                continue
            is_staff = p.track_id in self.staff_tracks or self._in_zone(*p.foot_point, obs.width, obs.height)
            if not is_staff and self.staff_embs and p.embedding is not None:
                if max(float(np.dot(p.embedding, e)) for e in self.staff_embs) >= 0.45:
                    self.staff_tracks.add(p.track_id)
                    is_staff = True
            (staff if is_staff else keep).append(p)
        if not staff and not self.ignore_zones:
            return obs, []

        def near_staff(d) -> bool:
            cx, cy = d.center
            if self._in_zone(cx, cy, obs.width, obs.height):
                return True
            for p in staff:
                x1, y1, x2, y2 = p.box
                pw, ph = x2 - x1, y2 - y1
                if x1 - .15 * pw <= cx <= x2 + .15 * pw and y1 - .1 * ph <= cy <= y2 + .1 * ph:
                    return True
            return False

        return replace(obs, persons=keep, phones=[d for d in obs.phones if not near_staff(d)],
                       objects=[d for d in obs.objects if not near_staff(d)]), staff

    def mark_staff(self, track_id: int) -> None:
        self.staff_tracks.add(track_id)
        self.not_staff.discard(track_id)
        emb = self.book.mean_embedding(track_id)
        if emb is not None:
            self.staff_embs.append(emb)
            self.staff_emb_of[track_id] = emb
        self.book.ids.pop(track_id, None)
        for e in self.events:
            if e.track_id == track_id:
                self.dismissed.add(e.alert_id)

    def unmark_staff(self, track_id: int) -> None:
        """Not the mentor (picked by mistake, or a student sitting in the mentor area, or mentor and student
        swapped places): tracked as a student again from now on."""
        self.staff_tracks.discard(track_id)
        self.not_staff.add(track_id)
        emb = self.staff_emb_of.pop(track_id, None)
        if emb is not None:
            self.staff_embs = [e for e in self.staff_embs if e is not emb]

    def verify(self, student_id: int, how: str = "mentor") -> None:
        self.verified[student_id] = (how, self.now)

    def begin(self) -> None:
        self.phase, self.begun_t = "exam", self.now

    # ------------------------------------------------------------------ per sample
    def update(self, obs: FrameObservation, frame=None) -> tuple[list[AlertCandidate], list[tuple[str, float]]]:
        self.now = obs.t
        self.book.update(obs, frame)
        for p in obs.persons:
            self.first_seen.setdefault(p.track_id, obs.t)
            self.last_seen[p.track_id] = obs.t
            ident = self.book.identity(p.track_id)
            sid = ident.student_id
            if sid is not None:
                self._student_last[sid] = obs.t
                self.student_first.setdefault(sid, obs.t)
                self._left_flagged.discard(sid)
                if ident.source in ("face", "manual") and sid not in self.verified:
                    self.verified[sid] = ("face" if ident.source == "face" else "mentor", obs.t)
        if self.phase == "checkin":
            return [], []  # students are arriving and looking at the camera: nothing is raised yet

        for q in obs.persons:
            if q.phone:
                self._flag(q.track_id, "phone", obs.t, 6)
        cands = self.rule_engine.update(obs)
        for c in cands:
            self._enrich(c, obs)
        cands += self._held_phones(obs)
        cands += self._second_look_phones(obs)
        cands += self._postures(obs)
        cands += self._head_down_still(obs)
        cands += self._stood_up(obs)
        cands += self._unnatural(obs)
        cands += self._hands_at_head(obs)
        cands += self._hand_on_face(obs)
        cands += self._one_hand_hidden(obs)
        cands += self._talking(obs)
        # Head down is how students think and write. It counts only with a hand out of sight under the desk at
        # the same time (holding a phone there): 15-16 Dec, room 403, the mentors' rule.
        hand_down = self.__dict__.setdefault("_hand_down_t", {})
        for p in obs.persons:
            if hand_below_desk(p):
                hand_down[p.track_id] = obs.t
        cands = [c for c in cands if c.type not in ("head_down_still", "head_hands")
                 or obs.t - hand_down.get(c.track_id, -1e9) <= 8.0]
        for c in cands:
            if c.type in ("head_down_still", "head_hands"):
                c.description = c.description.rstrip(".") + ", with a hand under the desk."
        photos = self._photos(obs)
        # the red flag says it all: no plain "phone visible" for the same person for a minute after it
        cands = [c for c in cands if not (c.type == "phone_visible" and c.track_id is not None
                                          and obs.t - self._photo_last.get(f"t{c.track_id}", -1e9) < 60)] + photos
        # one phone, one event: "phone visible" and "holding a phone" for the same person within a minute merge
        keep = []
        spots = self.__dict__.setdefault("_phone_evt_spots", [])  # (t, cx, cy, size) of recent phone events
        spots[:] = [x for x in spots if obs.t - x[0] < 60]
        for c in cands:
            if c.type in ("phone_visible", "phone_held") and c.track_id is not None:
                last = self.__dict__.setdefault("_phone_evt", {}).get(c.track_id, -1e9)
                if obs.t - last < 60:
                    continue
                # one phone in one spot is one event, whoever stands next to it (track numbers change as people
                # move: exam 34 raised 16 phone events for 13 'people')
                if c.boxes:
                    b = c.boxes[0]
                    cx, cy, size = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
                    if any(abs(x[1] - cx) <= 1.5 * max(size, x[3]) and abs(x[2] - cy) <= 1.5 * max(size, x[3]) for x in spots):
                        continue
                    spots.append((obs.t, cx, cy, size))
                self._phone_evt[c.track_id] = obs.t
            keep.append(c)
        cands = keep
        closed: list[tuple[str, float]] = []
        if self.policy.gaze_enabled:
            g, closed = self.gaze.update(obs, self.name_of)
            cands += g
        cands += self._left_seat(obs)
        cands += self._objects(obs)
        cands += self._unknown(obs)
        cands = [c for c in cands if c.type not in self.blocked]
        import re
        for c in cands:  # name everything in the description, the neighbours too
            c.description = re.sub(r"[Pp]erson #(\d+)", lambda m: self.name_of(int(m.group(1))), c.description)
            who = self.name_of(c.track_id) if c.track_id is not None else None
            if who:
                c.description = c.description.replace(f"Person #{c.track_id}", who).replace(
                    f"person #{c.track_id}", who)
                if who not in c.description.split(".")[0] and c.type != "extra_person":
                    c.description = f"{who}: {c.description}"
        return cands, closed

    def _enrich(self, c: AlertCandidate, obs: FrameObservation) -> None:
        cat, sev, wt, _ = EVENT_TYPES.get(c.type, ("other", "info", 0.0, c.type))
        c.category, c.severity, c.weight = cat, sev, wt
        if c.key.startswith("t") and c.key[1:].split(":")[0].isdigit():
            c.track_id = int(c.key[1:].split(":")[0])
        elif c.boxes:
            for p in obs.persons:  # phone alerts carry the person's box last
                if p.box == c.boxes[-1] and len(c.boxes) > 1:
                    c.track_id = p.track_id
                    break

    def _left_seat(self, obs: FrameObservation) -> list[AlertCandidate]:
        out = []
        live = {self.book.identity(p.track_id).student_id for p in obs.persons}
        for sid, last in self._student_last.items():
            if sid in live or sid in self._left_flagged:
                continue
            if obs.t - last >= self.policy.left_seat_s:
                self._left_flagged.add(sid)
                name = self.book.names.get(sid, f"Student {sid}")
                cat, sev, wt, _ = EVENT_TYPES["left_seat"]
                tid = next((t for t, i in self.book.ids.items() if i.student_id == sid), None)
                out.append(AlertCandidate(
                    "left_seat", f"s{sid}", obs.t, 0.9,
                    f"{name} has been away from the seat for {(obs.t - last) / 60:.1f} min.", [],
                    tid, cat, sev, wt, obs.t - last))
        return out

    # ------------------------------------------------------------------ live flags (box colours)
    def _flag(self, tid: int, flag: str, t: float, hold: float = 6.0) -> None:
        self.now_flags.setdefault(tid, {})[flag] = t + hold

    def flags_now(self, tid: int) -> list[str]:
        return [f for f, until in self.now_flags.get(tid, {}).items() if until >= self.now]

    def _held_phones(self, obs: FrameObservation) -> list[AlertCandidate]:
        """A phone seen up close in someone's hands or lap: attribution is certain (it was their own crop)."""
        out = []
        for tid, ph in obs.held_phones:
            holder = next((p for p in obs.persons if p.track_id == tid), None)
            g = self.gaze.g.get(tid)
            base = statistics.median(g.pit_hist) if g is not None and len(g.pit_hist) >= 8 else None
            looking_at_it = holder is not None and holder.pitch is not None and (
                (base is not None and holder.pitch - base <= -10) or holder.pitch <= -30)
            # someone using a phone looks down at it: then a weaker sighting counts (measured: a real phone in
            # the hands 0.37, a hand resting on a lap 0.40, so the score alone cannot decide)
            if ph.score < (0.3 if looking_at_it else 0.45):
                continue
            hist = [h for h in self._held.get(tid, []) if obs.t - h[0] <= 30] + [(obs.t, ph.score)]
            self._held[tid] = hist
            self._flag(tid, "phone", obs.t, 12)
            if (len(hist) >= 2 or ph.score >= 0.6) and obs.t - self._held_last.get(tid, -1e9) >= 60:
                self._held_last[tid] = obs.t
                cat, sev, wt, _ = EVENT_TYPES["phone_held"]
                holder = next((p for p in obs.persons if p.track_id == tid), None)
                where = "close to them, in the hands-and-lap area"
                if holder is not None and holder.kp is not None:
                    from app.vision.pose import wrists
                    size = max(ph.box[2] - ph.box[0], ph.box[3] - ph.box[1])
                    near = [w for w in wrists(holder.kp) if ph.box[0] - 1.5 * size <= w[0] <= ph.box[2] + 1.5 * size
                            and ph.box[1] - 1.5 * size <= w[1] <= ph.box[3] + 1.5 * size]
                    where = ("in both hands" if len(near) >= 2 else "at the hand" if near else
                             "on the desk or lap beside them, not in the hands")
                out.append(AlertCandidate(
                    "phone_held", f"t{tid}", obs.t, round(max(s for _, s in hist), 2),
                    f"A phone {where}: seen up close {len(hist)} time{'s' if len(hist) > 1 else ''} in the last 30 s.",
                    [ph.box] + ([holder.box] if holder is not None else []), tid, cat, sev, wt))
        return out

    def _second_look_phones(self, obs: FrameObservation) -> list[AlertCandidate]:
        """A phone found by the second check (OWLv2) on the desk or in the lap of a student who was already
        bowed over or hiding the hands: the case the first detector cannot see (a phone lying flat)."""
        out = []
        seen = self.__dict__.setdefault("_sl_seen", {})  # tid -> [(t, box)]
        for tid, ph in getattr(obs, "second_look", []) or []:
            # one sighting can be a paper corner or a pencil case (0.36 once): the same spot twice within a
            # minute is a phone (real ones were found 2-4 times in a row, room 404)
            size = max(ph.box[2] - ph.box[0], ph.box[3] - ph.box[1])
            hist = [x for x in seen.get(tid, []) if obs.t - x[0] <= 60]
            again = any(abs((x[1][0] + x[1][2]) / 2 - ph.center[0]) <= 1.5 * size
                        and abs((x[1][1] + x[1][3]) / 2 - ph.center[1]) <= 1.5 * size for x in hist)
            seen[tid] = hist + [(obs.t, ph.box)]
            if not again:
                continue
            self._flag(tid, "phone", obs.t, 12)
            if obs.t - self._held_last.get(tid, -1e9) < 60:
                continue
            self._held_last[tid] = obs.t
            cat, sev, wt, _ = EVENT_TYPES["phone_held"]
            holder = next((p for p in obs.persons if p.track_id == tid), None)
            out.append(AlertCandidate(
                "phone_held", f"t{tid}", obs.t, round(ph.score, 2),
                "A phone on the desk or in the lap while the head was bowed over it, found by the second check "
                "of the desk (it lies flat, so the first check could not see it).",
                [ph.box] + ([holder.box] if holder is not None else []), tid, cat, sev, wt))
        return out

    def _postures(self, obs: FrameObservation) -> list[AlertCandidate]:
        """Body pose: hands raised together like taking a photo (red flag); hands hidden under the desk while
        looking down (the hidden-phone posture)."""
        out = []
        st = self.__dict__.setdefault("_pose_state", {})  # (tid, kind) -> start t
        last = self.__dict__.setdefault("_pose_last", {})
        live = set()
        for p in obs.persons:
            g = self.gaze.g.get(p.track_id)
            base_pitch = statistics.median(g.pit_hist) if g is not None and len(g.pit_hist) >= 8 else None
            head_down = p.pitch is not None and base_pitch is not None and p.pitch - base_pitch <= -15
            # standing up and zipping a jacket also brings both hands together in front (room 404 at a break)
            for kind, on in (("photo_pose", p.photo_pose is True and p.standing is not True),
                             ("hands_hidden", p.hands_hidden is True and head_down)):
                key = (p.track_id, kind)
                if not on:
                    continue
                live.add(key)
                start = st.setdefault(key, obs.t)
                self._flag(p.track_id, "red flag" if kind == "photo_pose" else "hands hidden", obs.t, 4)
                need = 2.0 if kind == "photo_pose" else 6.0
                if obs.t - start < need or obs.t - last.get(key, -1e9) < 60 or kind in self.blocked:
                    continue
                last[key] = obs.t
                cat, sev, wt, _ = EVENT_TYPES[kind]
                if kind == "photo_pose":
                    text = (f"Red flag: both hands were held up together in front for {obs.t - start:.0f} s, the "
                            f"posture of taking a photo of the paper or the screen{' with a phone in them' if p.phone else ''}. "
                            f"A clear sign of intent to copy; check the clip.")
                else:
                    text = (f"Both hands were out of sight under the desk while looking down for {obs.t - start:.0f} s: "
                            f"the usual way a phone is used in secret.")
                out.append(AlertCandidate(kind, f"t{p.track_id}", obs.t, 0.6, text, [p.box], p.track_id, cat, sev, wt))
        for k in [k for k in st if k not in live]:
            del st[k]
        return out

    def _head_down_still(self, obs: FrameObservation) -> list[AlertCandidate]:
        """Head far down (>= 20 deg below the student's own usual pitch) and not moving for 10 s."""
        if "head_down_still" in self.blocked:
            return []
        hist = self.__dict__.setdefault("_head_hist", {})  # tid -> [(t, pitch, yaw, cx, cy, face_w)]
        last = self.__dict__.setdefault("_head_last", {})
        out = []
        for p in obs.persons:
            if p.pitch is None or p.face_box is None:
                continue
            fw = max(1.0, p.face_box[2] - p.face_box[0])
            cx, cy = (p.face_box[0] + p.face_box[2]) / 2, (p.face_box[1] + p.face_box[3]) / 2
            h = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 12] + [(obs.t, p.pitch, p.yaw or 0.0, cx, cy, fw)]
            hist[p.track_id] = h
            g = self.gaze.g.get(p.track_id)
            if g is None or len(g.pit_hist) < 8:
                continue
            base = statistics.median(g.pit_hist)
            win = [x for x in h if obs.t - x[0] <= 10]
            if len(win) < 5 or obs.t - win[0][0] < 9.0:
                continue
            down = all(x[1] - base <= -20 for x in win)
            still = (statistics.pstdev([x[1] for x in win]) <= 4 and statistics.pstdev([x[2] for x in win]) <= 5
                     and max(abs(x[3] - win[0][3]) + abs(x[4] - win[0][4]) for x in win) <= 0.35 * fw)
            if down and still:
                self._flag(p.track_id, "head down", obs.t, 3)
                if obs.t - last.get(p.track_id, -1e9) >= 60:
                    last[p.track_id] = obs.t
                    cat, sev, wt, _ = EVENT_TYPES["head_down_still"]
                    drop = statistics.mean(x[1] for x in win) - base
                    out.append(AlertCandidate(
                        "head_down_still", f"t{p.track_id}", obs.t, 0.6,
                        f"Head held {abs(drop):.0f}° lower than usual and not moving for {obs.t - win[0][0]:.0f} s: "
                        f"how a phone in the lap or under the desk is read.", [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if t not in {q.track_id for q in obs.persons} and obs.t - hist[t][-1][0] > 15]:
            del hist[tid]
        out += self._bowed_still(obs, last)
        return out

    def _is_up(self, p) -> bool:
        """Standing now (from _stood_up's seated baseline)."""
        return bool(self.__dict__.get("_up_now", {}).get(p.track_id))

    def _stood_up(self, obs: FrameObservation) -> list[AlertCandidate]:
        """Nobody stands during an exam. Each student's seated position is learned once they sit still for 20 s
        (box top and height); standing = the top rising by 45% of that seated height, with a taller box, for 3 s. Box SHAPE does not
        work: from room 403's corner camera a seated student near it is 2.2x taller than wide. A mentor walking
        around never sits still, so never gets a seat. A student who gets a new track while standing up takes
        over the seat they just left."""
        hist = self.__dict__.setdefault("_st_hist", {})   # tid -> [(t, top, h, cx, w)]
        seats = self.__dict__.setdefault("_seats", {})     # tid -> {top, h, box, last_t, ev}
        since = self.__dict__.setdefault("_up_since", {})
        up_now: dict[int, bool] = {}
        live = {p.track_id for p in obs.persons}
        out = []
        # a shift everyone shares is the camera (moved, zoomed), not a student standing up
        shifts = [(q.box[1] - seats[q.track_id]["top"]) / seats[q.track_id]["h"] for q in obs.persons if q.track_id in seats]
        common = statistics.median(shifts) if len(shifts) >= 3 else 0.0
        for p in obs.persons:
            x1, y1, x2, y2 = p.box
            h, w = y2 - y1, x2 - x1
            if h < 30 or w < 15:
                continue
            hh = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 180] + [(obs.t, y1, h, (x1 + x2) / 2, w)]
            hist[p.track_id] = hh
            seat = seats.get(p.track_id)
            old = [x for x in hh if obs.t - x[0] > 6]
            if len(old) >= 12 and old[-1][0] - old[0][0] >= 20:
                mw = statistics.median(x[4] for x in old)
                still = (statistics.pstdev([x[3] for x in old]) <= 0.15 * mw
                         and statistics.pstdev([x[1] for x in old]) <= 0.12 * statistics.median(x[2] for x in old))
                if still:
                    seat = seats[p.track_id] = {"top": statistics.median(x[1] for x in old),
                                                "h": statistics.median(x[2] for x in old), "box": p.box,
                                                "last_t": obs.t, "ev": (seat or {}).get("ev", -1e9)}
            if seat is None:  # a new track: the seat of a student who just vanished right here
                for tid, st in seats.items():
                    if tid not in live and obs.t - st["last_t"] <= 20 and _overlap_frac(st["box"], p.box) > 0.3:
                        seat = seats[p.track_id] = dict(st); break
            if seat is None:
                # no seat yet (standing since the exam began, or just walked in): compare with the students
                # sitting at the same depth of the room (15 Dec, room 403: a student stood 25 s from the start)
                seat = self.__dict__.setdefault("_free_seats", {}).setdefault(p.track_id, {"ev": -1e9, "box": p.box})
                seat["box"] = p.box
                age = obs.t - hh[0][0]
                if (not getattr(self.policy, "standing_without_seat", False) or not standing_in_row(p, obs.persons)
                        or age < 5.0 or p.standing is False):
                    since.pop(p.track_id, None)
                    continue
            else:
                # standing up raises the head by about half the seated height and shows the legs (a taller box);
                # sitting up straight after hunching over the desk raises it ~30% and does not (demo video)
                # the body pose says "seated" (thighs level with the hips): a box that grew to show the legs
                # (16 Dec, exam 49: 8 seated students "stood up" that way)
                risen = (y1 - seat["top"]) / seat["h"] - common < -0.45 and h >= 1.15 * seat["h"] and p.standing is not False
                if not risen:
                    seat["last_t"], seat["box"] = obs.t, p.box
                    since.pop(p.track_id, None)
                    continue
            up_now[p.track_id] = True
            start = since.setdefault(p.track_id, obs.t)
            self._flag(p.track_id, "standing", obs.t, 4)
            if obs.t - start >= 3.0 and obs.t - seat["ev"] >= 120 and "stood_up" not in self.blocked:
                seat["ev"] = obs.t
                for st in seats.values():  # the seat it came from shares the cooldown
                    if st is not seat and _overlap_frac(st["box"], seat["box"]) > 0.5:
                        st["ev"] = obs.t
                cat, sev, wt, _ = EVENT_TYPES["stood_up"]
                how = "Stood up from the seat" if "top" in seat else "Standing while the others sit"
                out.append(AlertCandidate(
                    "stood_up", f"t{p.track_id}", obs.t, 0.7,
                    f"{how} for {obs.t - start:.0f} s during the exam.", [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if t not in live and obs.t - hist[t][-1][0] > 60]:
            del hist[tid]
        for tid in [t for t in since if t not in live]:
            del since[tid]
        self._up_now = up_now
        return out

    def _unnatural(self, obs: FrameObservation) -> list[AlertCandidate]:
        """Leaning far to the side (towards a neighbour) or the body turned sideways, for 5 s, measured against
        the student's own usual sitting position: head offset from the shoulder middle, and shoulder width."""
        if "unnatural_pose" in self.blocked:
            return []
        from app.vision.pose import head_bow
        hist = self.__dict__.setdefault("_lean_hist", {})  # tid -> [(t, lateral, sw)]
        last = self.__dict__.setdefault("_lean_last", {})
        out = []
        for p in obs.persons:
            if p.kp is None or self._is_up(p):
                continue
            b = head_bow(p.kp)
            if b is None:
                continue
            _, hx, _, sw = b
            smx = float(p.kp[5][0] + p.kp[6][0]) / 2
            h = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 120] + [(obs.t, (hx - smx) / sw, sw)]
            hist[p.track_id] = h
            if len(h) < 20 or obs.t - h[0][0] < 20:
                continue  # learn the usual position first
            old = [x for x in h if obs.t - x[0] > 5]
            base_lat = statistics.median(x[1] for x in old)
            base_sw = statistics.median(x[2] for x in old)
            win = [x for x in h if obs.t - x[0] <= 5]
            if len(win) < 4 or obs.t - win[0][0] < 4.0:
                continue
            lean = all(abs(x[1] - base_lat) >= 0.5 for x in win) and \
                (all(x[1] - base_lat >= 0.5 for x in win) or all(x[1] - base_lat <= -0.5 for x in win))
            turned = all(x[2] <= 0.55 * base_sw for x in win)
            if not (lean or turned):
                continue
            self._flag(p.track_id, "leaning", obs.t, 3)
            if obs.t - last.get(p.track_id, -1e9) < 60:
                continue
            last[p.track_id] = obs.t
            side = "to the right" if win[-1][1] - base_lat > 0 else "to the left"
            what = f"Leaning far {side} of the usual sitting position" if lean else "Body turned sideways"
            cat, sev, wt, _ = EVENT_TYPES["unnatural_pose"]
            out.append(AlertCandidate("unnatural_pose", f"t{p.track_id}", obs.t, 0.55,
                                      f"{what} for 5 s or more (towards a neighbour?).", [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if obs.t - hist[t][-1][0] > 30]:
            del hist[tid]
        return out

    def _hands_at_head(self, obs: FrameObservation) -> list[AlertCandidate]:
        """Head down with the hands up at the head or face for 10 s: not writing. A phone is easily hidden in
        the hands like this (room 404, 14 Dec), but a student thinking sits the same way, so it is a 'watch'
        signal; the observer also sends this student's head and hands to the second look (OWLv2), and a phone
        found there becomes a serious event of its own."""
        if "head_hands" in self.blocked:
            return []
        from app.vision.observe import hands_at_head
        hist = self.__dict__.setdefault("_hah_hist", {})  # tid -> [(t, on)]
        last = self.__dict__.setdefault("_hah_last", {})
        room = self.__dict__.get("_bow_room") or []
        norm = statistics.median(x[2] for x in room) if len(room) >= 20 else None
        out = []
        out += self._face_covered(obs, last)
        for p in obs.persons:
            if p.kp is None or self._is_up(p):
                continue
            g = self.gaze.g.get(p.track_id)
            base = statistics.median(g.pit_hist) if g is not None and len(g.pit_hist) >= 8 else None
            on = hands_at_head(p, base, norm)
            h = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 12] + [(obs.t, on)]
            hist[p.track_id] = h
            win = [x for x in h if obs.t - x[0] <= 10]
            if not on or len(win) < 5 or obs.t - win[0][0] < 9.0 or sum(x[1] for x in win) < 0.8 * len(win):
                continue
            self._flag(p.track_id, "hands at head", obs.t, 3)
            if obs.t - last.get(p.track_id, -1e9) < 90:
                continue
            last[p.track_id] = obs.t
            cat, sev, wt, _ = EVENT_TYPES["head_hands"]
            out.append(AlertCandidate(
                "head_hands", f"t{p.track_id}", obs.t, 0.5,
                f"Head down with the hands at the head for {obs.t - win[0][0]:.0f} s, not writing. A phone can be "
                f"hidden in the hands like this; the hands were checked again by the second look. Watch the clip.",
                [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if obs.t - hist[t][-1][0] > 15]:
            del hist[tid]
        return out

    @staticmethod
    def _head_point(p):
        """Head position and shoulder width; when the pose cannot see the head, the face or the top of the box."""
        from app.vision.pose import head_bow
        hb = head_bow(p.kp) if p.kp is not None else None
        if hb is not None:
            return hb[1], hb[2], hb[3]
        x1, y1, x2, y2 = p.box
        if p.face_box is not None:
            return (p.face_box[0] + p.face_box[2]) / 2, (p.face_box[1] + p.face_box[3]) / 2, 0.35 * (x2 - x1)
        return (x1 + x2) / 2, y1 + 0.15 * (y2 - y1), 0.35 * (x2 - x1)

    def _hand_on_face(self, obs: FrameObservation) -> list[AlertCandidate]:
        """A hand held still on the face for 8 s with the head down or the face hidden, whatever the other hand
        does (room 403: a student held his head in one hand while the other lay on the desk; the older rule read
        that other hand as writing). A writing hand moves; a hand that hides the face stays put."""
        if "head_hands" in self.blocked:
            return []
        from app.vision.pose import wrists
        hist = self.__dict__.setdefault("_hof_hist", {})  # tid -> [(t, wx, wy, sw, hidden_or_down)]
        last = self.__dict__.setdefault("_hah_last", {})
        out = []
        for p in obs.persons:
            if p.kp is None or self._is_up(p):
                continue
            hx, hy, sw = self._head_point(p)
            near = [w for w in wrists(p.kp, 0.3) if abs(w[0] - hx) <= 0.45 * sw and -0.6 * sw <= w[1] - hy <= 0.45 * sw]
            h = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 12]
            if near:
                w = min(near, key=lambda q: (q[0] - hx) ** 2 + (q[1] - hy) ** 2)
                low = p.face_box is None or (p.pitch is not None and p.pitch <= -20)
                h.append((obs.t, w[0], w[1], sw, low))
            hist[p.track_id] = h
            win = [x for x in h if obs.t - x[0] <= 8]
            if not near or len(win) < 5 or obs.t - win[0][0] < 7.0:
                continue
            msw = statistics.median(x[3] for x in win)
            moved = (max(x[1] for x in win) - min(x[1] for x in win) + max(x[2] for x in win) - min(x[2] for x in win)) / msw
            if moved > 0.35 or sum(x[4] for x in win) < 0.5 * len(win):
                continue
            self._flag(p.track_id, "hands at head", obs.t, 3)
            if obs.t - last.get(p.track_id, -1e9) < 90:
                continue
            last[p.track_id] = obs.t
            cat, sev, wt, _ = EVENT_TYPES["head_hands"]
            out.append(AlertCandidate(
                "head_hands", f"t{p.track_id}", obs.t, 0.5,
                f"Head down with a hand held still on the face for {obs.t - win[0][0]:.0f} s, the face hidden. A phone "
                f"can be held like this; the second look checked the hands. Watch the clip.", [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if not hist[t] or obs.t - hist[t][-1][0] > 15]:
            del hist[tid]
        return out

    def _one_hand_hidden(self, obs: FrameObservation) -> list[AlertCandidate]:
        """One hand kept out of sight below the desk for 20 s while the other is on the desk and the head is down:
        the way a phone in the lap is used with one hand. A watch signal: some students rest a hand in the lap."""
        if "one_hand_hidden" in self.blocked:
            return []
        hist = self.__dict__.setdefault("_ohh_hist", {})  # tid -> [(t, on)]
        last = self.__dict__.setdefault("_ohh_last", {})
        out = []
        for p in obs.persons:
            if p.kp is None or self._is_up(p):
                continue
            c1, c2 = float(p.kp[9][2]), float(p.kp[10][2])
            if min(c1, c2) >= 0.15 or max(c1, c2) < 0.4 or float(min(p.kp[5][2], p.kp[6][2])) < 0.3:
                on = False  # both hands seen, both hidden, or the body itself not seen
            else:
                g = self.gaze.g.get(p.track_id)
                base = statistics.median(g.pit_hist) if g is not None and len(g.pit_hist) >= 8 else None
                on = (p.pitch is not None and (p.pitch <= -25 or (base is not None and p.pitch - base <= -10))) \
                    or p.face_box is None
            h = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 25] + [(obs.t, on)]
            hist[p.track_id] = h
            win = [x for x in h if obs.t - x[0] <= 20]
            if not on or len(win) < 10 or obs.t - win[0][0] < 19 or sum(x[1] for x in win) < 0.8 * len(win):
                continue
            self._flag(p.track_id, "hand hidden", obs.t, 3)
            if obs.t - last.get(p.track_id, -1e9) < 120:
                continue
            last[p.track_id] = obs.t
            cat, sev, wt, _ = EVENT_TYPES["one_hand_hidden"]
            out.append(AlertCandidate(
                "one_hand_hidden", f"t{p.track_id}", obs.t, 0.45,
                "One hand kept below the desk, out of sight, for 20 s while looking down; the other hand on the desk. "
                "A phone in the lap is often used like this. Watch the clip.", [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if obs.t - hist[t][-1][0] > 30]:
            del hist[tid]
        return out

    def _face_covered(self, obs: FrameObservation, last: dict) -> list[AlertCandidate]:
        """The same posture when the body pose cannot see it: with a hood and both hands over the head the pose
        model finds no head or wrists (room 404, 14 Dec). What remains is the face: clearly visible before
        (28 px or more in most samples of the last minute) and gone for 15 s while the student sits in place."""
        fh = self.__dict__.setdefault("_face_hist", {})  # tid -> [(t, face_ok)]
        out = []
        for p in obs.persons:
            seen = p.face_box is not None
            ok = seen and p.face_box[2] - p.face_box[0] >= 28
            h = [x for x in fh.get(p.track_id, []) if obs.t - x[0] <= 90] + [(obs.t, ok, seen)]
            fh[p.track_id] = h
            if seen or self._is_up(p):
                continue
            recent = [x for x in h if obs.t - x[0] <= 15]
            before = [x for x in h if 15 < obs.t - x[0] <= 90]
            if len(recent) < 6 or recent[-1][0] - recent[0][0] < 14 or sum(x[2] for x in recent) > 0.1 * len(recent):
                continue
            if len(before) < 10 or sum(x[1] for x in before) < 0.6 * len(before):
                continue  # a face that was never clearly seen (back row, small) proves nothing
            self._flag(p.track_id, "hands at head", obs.t, 3)
            if obs.t - last.get(p.track_id, -1e9) < 90:
                continue
            last[p.track_id] = obs.t
            cat, sev, wt, _ = EVENT_TYPES["head_hands"]
            out.append(AlertCandidate(
                "head_hands", f"t{p.track_id}", obs.t, 0.45,
                "Face covered or hidden for 15 s while sitting in place (it was clearly visible before): head down "
                "with the hands over the face or under a hood. A phone can be hidden like this; the second look "
                "checked the hands. Watch the clip.", [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in fh if obs.t - fh[t][-1][0] > 30]:
            del fh[tid]
        return out

    def _bowed_still(self, obs: FrameObservation, last: dict) -> list[AlertCandidate]:
        """The same rule from the body pose, for a head bowed so far that the face is hidden (no head angle).
        Each student is compared with the rest of the class, because camera height changes what 'upright'
        looks like. Measured: room 404 students sit at +0.38..+0.68 shoulder widths above the shoulders, the
        student reading a phone on his laptop (exam 30) at -0.18 with the face hidden; students writing in the
        demo stay within 0.2 of their room's norm."""
        from app.vision.pose import head_bow
        room = self.__dict__.setdefault("_bow_room", [])  # (t, tid, bow)
        hist = self.__dict__.setdefault("_bow_hist", {})  # tid -> [(t, bow, hx, hy, sw)]
        for p in obs.persons:
            b = head_bow(p.kp) if p.kp is not None and p.standing is not True else None
            if b is None:
                continue
            room.append((obs.t, p.track_id, b[0]))
            hist[p.track_id] = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 12] + [(obs.t, *b)]
        room[:] = [x for x in room if obs.t - x[0] <= 60][-3000:]
        if len(room) < 20 or len({x[1] for x in room}) < 3:
            return []
        norm = statistics.median(x[2] for x in room)
        out = []
        for p in obs.persons:
            win = [x for x in hist.get(p.track_id, []) if obs.t - x[0] <= 10]
            if len(win) < 5 or win[-1][0] != obs.t or obs.t - win[0][0] < 9.0:
                continue
            bowed = [x for x in win if x[1] <= norm - 0.40 and x[1] <= 0.10]
            sw = statistics.median(x[4] for x in win)
            move = (max(x[2] for x in win) - min(x[2] for x in win) + max(x[3] for x in win) - min(x[3] for x in win)) / sw
            if len(bowed) < 0.8 * len(win) or move > 0.8:
                continue
            self._flag(p.track_id, "head down", obs.t, 3)
            if obs.t - last.get(p.track_id, -1e9) < 60:
                continue
            last[p.track_id] = obs.t
            cat, sev, wt, _ = EVENT_TYPES["head_down_still"]
            hidden = " with the face hidden" if p.face_box is None else ""
            out.append(AlertCandidate(
                "head_down_still", f"t{p.track_id}", obs.t, 0.6,
                f"Head bowed far lower than the rest of the class{hidden} and not moving for "
                f"{obs.t - win[0][0]:.0f} s, not writing: how a phone on the desk or in the lap is read.",
                [p.box], p.track_id, cat, sev, wt))
        for tid in [t for t in hist if obs.t - hist[t][-1][0] > 15]:
            del hist[tid]
        return out

    def _speaking(self, tid: int) -> bool:
        m = [v for t, v in self._mouth.get(tid, []) if self.now - t <= 6]
        if len(m) < 3:
            return False
        mean = sum(m) / len(m)
        sd = (sum((v - mean) ** 2 for v in m) / len(m)) ** 0.5
        return sd >= 0.035 and max(m) - min(m) >= 0.09

    def _talking(self, obs: FrameObservation) -> list[AlertCandidate]:
        """Two neighbours talking: turned to each other, or one turned to the other with the mouth moving."""
        if "talking" in self.blocked:
            return []
        for p in obs.persons:
            if p.mouth is not None:
                self._mouth[p.track_id] = [x for x in self._mouth.get(p.track_id, []) if obs.t - x[0] <= 8] + [(obs.t, p.mouth)]
        out, active = [], set()
        mut = self.__dict__.setdefault("_mutual_last", {})
        g = self.gaze.g
        for p in obs.persons:
            a = g.get(p.track_id)
            if a is None or a.run_start is None or a.cls not in ("left", "right") or a.target_tid is None:
                continue
            b = g.get(a.target_tid)
            mutual = (b is not None and b.run_start is not None and b.cls in ("left", "right") and b.target_tid == p.track_id)
            speaking = self._speaking(p.track_id) or (b is not None and self._speaking(a.target_tid))
            pair = tuple(sorted((p.track_id, a.target_tid)))
            mut = self.__dict__.setdefault("_mutual_last", {})
            if mutual:
                mut[pair] = obs.t
            # a conversation: they turned to each other, and one keeps turned to the other (glances back are short
            # at a distance where lips are too small to see: room 403, faces ~29 px)
            ongoing = obs.t - mut.get(pair, -1e9) <= 20
            if not (mutual or speaking or ongoing):
                continue
            if pair in active:
                continue
            active.add(pair)
            start = self._talk_start.setdefault(pair, obs.t)
            for tid in pair:
                self._flag(tid, "talking", obs.t, 4)
            if obs.t - start >= 5.0 and obs.t - self._talk_last.get(pair, -1e9) >= 90:
                self._talk_last[pair] = obs.t
                cat, sev, wt, _ = EVENT_TYPES["talking"]
                why = "turned to each other" if mutual else "turned to a neighbour"
                if speaking:
                    why += ", mouth moving"
                boxes = [q.box for q in obs.persons if q.track_id in pair]
                out.append(AlertCandidate(
                    "talking", f"t{pair[0]}-t{pair[1]}", obs.t, 0.7 if (mutual and speaking) else 0.55,
                    f"{self.name_of(pair[0])} and {self.name_of(pair[1])} were talking ({why}) for "
                    f"{obs.t - start:.0f} s or more.", boxes, p.track_id, cat, sev, wt,
                    also=[t for t in pair if t != p.track_id]))
        # Talking in turns: one speaks turned to the other, then the other answers turned back (15 Dec, room 403:
        # never both at once, so "turned to each other" missed it). Measured against the class's usual direction,
        # because a student turned to her neighbour half the time makes that her own "usual".
        for pair, strong in self._turn_taking(obs):
            if pair in active:
                continue
            active.add(pair)
            mut[pair] = obs.t
            start = self._talk_start.setdefault(pair, obs.t)
            for tid in pair:
                self._flag(tid, "talking", obs.t, 4)
            if obs.t - start >= 5.0 and obs.t - self._talk_last.get(pair, -1e9) >= 90:
                self._talk_last[pair] = obs.t
                cat, sev, wt, _ = EVENT_TYPES["talking"]
                boxes = [q.box for q in obs.persons if q.track_id in pair]
                out.append(AlertCandidate(
                    "talking", f"t{pair[0]}-t{pair[1]}", obs.t, 0.6,
                    f"{self.name_of(pair[0])} and {self.name_of(pair[1])} were talking (turned to each other in turns) "
                    f"for {obs.t - start:.0f} s or more.", boxes, strong, cat, sev, wt,
                    also=[t for t in pair if t != strong]))
        seen = self.__dict__.setdefault("_talk_seen", {})
        for k in active:
            seen[k] = obs.t
        # a pause of up to 6 s (looking at the paper between sentences) does not end the conversation
        self._talk_start = {k: v for k, v in self._talk_start.items() if k in active or obs.t - seen.get(k, -1e9) <= 6}
        return out

    def _turn_taking(self, obs: FrameObservation) -> list[tuple[tuple[int, int], int]]:
        """Pairs of neighbours who, within 20 s, each turned towards the other (one of them clearly).
        Returns (pair, the one who turned hardest)."""
        if getattr(self.policy, "exam_type", "paper") == "pc_lab":
            return []  # in a lab everyone faces their own screen at their own angle
        yaws = [p.yaw for p in obs.persons if p.yaw is not None]
        if len(yaws) < 3:
            return []
        room = statistics.median(yaws)
        log = self.__dict__.setdefault("_toward", {})  # (from, to) -> [(t, degrees towards)]
        seen = self.__dict__.setdefault("_yaw_seen", {})  # tid -> [t] samples with a head direction
        for p in obs.persons:
            if p.yaw is None:
                continue
            seen[p.track_id] = [x for x in seen.get(p.track_id, []) if obs.t - x <= 20.0] + [obs.t]
            rel = p.yaw - room  # positive = turned towards the right of the picture
            side = "right" if rel > 0 else "left"
            q = self.gaze.target_of(p, side, obs)
            if q is None or abs(rel) < 10:
                continue
            ph, qh = p.box[3] - p.box[1], q.box[3] - q.box[1]
            if max(ph, qh) > 1.8 * min(ph, qh) or abs(p.center[1] - q.center[1]) > max(ph, qh):
                continue  # not a neighbour: much nearer or farther from the camera
            log.setdefault((p.track_id, q.track_id), []).append((obs.t, abs(rel)))
        win = 20.0
        for k in list(log):
            log[k] = [x for x in log[k] if obs.t - x[0] <= win]
            if not log[k]:
                del log[k]
        out, done = [], set()
        for (a, b), xs in log.items():
            pair = tuple(sorted((a, b)))
            if pair in done or (b, a) not in log:
                continue
            ys = log[(b, a)]
            sa, sb = sum(d >= 40 for _, d in xs), sum(d >= 40 for _, d in ys)
            # the one answering often turns only a little (eyes more than head): 10 degrees, 4 times, is enough
            # when the other turns clearly; without a clear turn both need 18 degrees
            if max(sa, sb) >= 4:
                ok = len(xs) >= 4 and len(ys) >= 4
            else:
                ok = sum(d >= 18 for _, d in xs) >= 4 and sum(d >= 18 for _, d in ys) >= 4 and max(sa, sb) >= 2
            # one of them turns back and forth (a conversation); both turned all the time is how they sit
            frac = lambda tid, n: n / max(1, len(seen.get(tid, [])))  # noqa: E731
            if min(frac(a, len(xs)), frac(b, len(ys))) > 0.8:
                ok = False
            if not ok or obs.t - max(xs[-1][0], ys[-1][0]) > 6:
                continue  # nobody clearly turned, or the conversation is over
            done.add(pair)
            out.append((pair, a if sa >= sb else b))
        return out

    def _photos(self, obs: FrameObservation) -> list[AlertCandidate]:
        """A phone held by a student and pointed at a monitor, laptop or paper: taking a photo of the exam."""
        if "phone_photo" in self.blocked:
            return []
        screens = [o for o in obs.objects if o.label in ("tv", "laptop", "book")]
        desk = [o for o in obs.objects if o.label in ("mouse", "keyboard")]
        out, seen = [], set()
        held = {id(ph): tid for tid, ph in obs.held_phones}
        # Where phones lie still: a phone in the same spot for 8 s is lying on the desk, not held up for a photo.
        # (14 Dec, room 403: one phone lying flat on a notebook raised 8 red flags for 7 students around it.)
        spots = self.__dict__.setdefault("_phone_spots", [])  # [cx, cy, size, first_t, last_t]
        flagged = self.__dict__.setdefault("_photo_spots", [])  # (t, cx, cy, size) of recent red flags
        flagged[:] = [f for f in flagged if obs.t - f[0] <= 120]
        phones_now = list(obs.phones) + [ph for _, ph in obs.held_phones]
        for ph in phones_now:
            cx, cy = ph.center
            size = max(ph.box[2] - ph.box[0], ph.box[3] - ph.box[1])
            sp = next((x for x in spots if abs(x[0] - cx) <= 0.5 * max(size, x[2]) and abs(x[1] - cy) <= 0.5 * max(size, x[2])), None)
            if sp is None:
                spots.append([cx, cy, size, obs.t, obs.t])
            else:
                sp[4] = obs.t
        spots[:] = [x for x in spots if obs.t - x[4] <= 4][-300:]
        from app.vision.pose import wrists
        for ph in phones_now:
            if ph.score < self.rules.phone_min_score or not screens:
                continue
            cx, cy = ph.center
            size = max(ph.box[2] - ph.box[0], ph.box[3] - ph.box[1])
            if any(o.box[0] <= cx <= o.box[2] and o.box[1] <= cy <= o.box[3] for o in desk):
                continue  # on the keyboard or a mouse: not a raised phone
            sp = next((x for x in spots if abs(x[0] - cx) <= 0.5 * max(size, x[2]) and abs(x[1] - cy) <= 0.5 * max(size, x[2])), None)
            if sp is not None and sp[4] - sp[3] >= 8:
                continue  # lying still in one spot: on the desk
            if any(abs(f[1] - cx) <= 1.5 * max(size, f[3]) and abs(f[2] - cy) <= 1.5 * max(size, f[3]) for f in flagged):
                continue  # this phone already raised its red flag: one phone, one red flag
            target = None
            for sc in screens:
                x1, y1, x2, y2 = sc.box
                sh = y2 - y1
                if sc.label == "book":  # held up ABOVE the paper; a phone lying on or beside it is not a photo
                    m = size * 0.5
                    ok = x1 - m <= cx <= x2 + m and y1 - 4 * size <= cy <= y1 + 0.25 * sh
                elif sc.label == "laptop":  # in front of the lid (upper part), not lying by the keyboard
                    ok = x1 <= cx <= x2 and y1 <= cy <= y1 + 0.6 * sh
                else:  # in front of the monitor itself, not on the desk below it
                    ok = x1 <= cx <= x2 and y1 <= cy <= y2 - 0.1 * sh
                if ok:
                    target = sc
                    break
            if target is None:
                continue
            if id(ph) in held:
                tid = held[id(ph)]
                p = next((q for q in obs.persons if q.track_id == tid), None)
                if p is None:
                    continue
                holders, cost = [(0.0, p)], 0.0
            else:
                holders = phone_holders(ph, obs.persons)
                if not holders:
                    continue
                cost, p = holders[0]
            # held: the holder's hand is on the phone (pose); without seeing a hand on it, no red flag
            hands = [w for w in (wrists(p.kp, 0.2) if p.kp is not None else [])
                     if ph.box[0] - 1.5 * size - 8 <= w[0] <= ph.box[2] + 1.5 * size + 8
                     and ph.box[1] - 1.5 * size - 8 <= w[1] <= ph.box[3] + 1.5 * size + 8]
            if not hands:
                continue
            key = f"t{p.track_id}"
            if key in seen:
                continue
            seen.add(key)
            self._flag(p.track_id, "red flag", obs.t, 15)
            hist = [x for x in self._photo_hist.get(key, []) if obs.t - x <= self.policy.photo_window * 0.6] + [obs.t]
            self._photo_hist[key] = hist
            if len(hist) < self.policy.photo_min_samples or obs.t - self._photo_last.get(key, -1e9) < 60:
                continue
            self._photo_last[key] = obs.t
            flagged.append((obs.t, cx, cy, size))
            what = {"tv": "a monitor", "laptop": "a laptop", "book": "paper"}[target.label]
            close = ""
            if len(holders) > 1 and holders[1][0] - cost < 0.15:
                close = (f" {self.name_of(p.track_id)} and {self.name_of(holders[1][1].track_id)} sit close together; "
                         f"the clip shows whose hand it is.")
            cat, sev, wt, _ = EVENT_TYPES["phone_photo"]
            out.append(AlertCandidate(
                "phone_photo", key, obs.t, round(ph.score, 2),
                f"Red flag: a phone was held up in the hand and pointed at {what}, which looks like taking a photo of the exam. "
                f"A clear sign of intent to copy or share it.{close}", [ph.box, target.box, p.box], p.track_id, cat, sev, wt))
        self._photo_hist = {k: v for k, v in self._photo_hist.items() if k in seen or (v and obs.t - v[-1] <= 3)}
        return out

    def _objects(self, obs: FrameObservation) -> list[AlertCandidate]:
        """A laptop or book in front of a person (the desk is below the face, in the lower box)."""
        out, active = [], set()
        for o in obs.objects:
            typ = {"laptop": "laptop_visible", "book": "book_visible", "calculator": "calculator_visible"}.get(o.label)
            if typ is None or typ in self.blocked:
                continue
            cx, cy = o.center
            best = None
            for p in obs.persons:
                x1, y1, x2, y2 = p.box
                w, h = x2 - x1, y2 - y1
                if x1 - 0.3 * w <= cx <= x2 + 0.3 * w and y1 + 0.3 * h <= cy <= y2 + 0.6 * h:
                    d = abs(cx - (x1 + x2) / 2)
                    if best is None or d < best[0]:
                        best = (d, p)
            if best is None:
                continue
            p = best[1]
            k = (p.track_id, typ)
            active.add(k)
            start = self._obj_streak.setdefault(k, obs.t)
            last = self._obj_last.get(k, -1e9)
            if obs.t - start >= self.policy.object_dwell_s and obs.t - last >= 300:
                self._obj_last[k] = obs.t
                cat, sev, wt, label = EVENT_TYPES[typ]
                what = {"laptop": "A laptop", "calculator": "A calculator"}.get(o.label, "A book or notebook")
                out.append(AlertCandidate(typ, f"t{p.track_id}", obs.t, round(o.score, 2),
                                          f"{what} was in front of {self.name_of(p.track_id)} for "
                                          f"{obs.t - start:.0f} s.", [o.box, p.box], p.track_id, cat, sev, wt))
        self._obj_streak = {k: v for k, v in self._obj_streak.items() if k in active}
        return out

    def _unknown(self, obs: FrameObservation) -> list[AlertCandidate]:
        """A face seen clearly many times that matches nobody on the list."""
        if self.book.gallery is None or "unknown_person" in self.blocked:
            return []
        out = []
        for p in obs.persons:
            tid = p.track_id
            if tid in self._unknown_flagged or self.book.identity(tid).student_id is not None:
                continue
            n, best = self.book.faces_seen(tid)
            if n >= 12 and best < self.book.accept - 0.15 and obs.t - self.first_seen.get(tid, obs.t) >= self.policy.unknown_after_s:
                self._unknown_flagged.add(tid)
                cat, sev, wt, _ = EVENT_TYPES["unknown_person"]
                out.append(AlertCandidate("unknown_person", f"t{tid}", obs.t, round(max(0.0, 1 - best), 2),
                                          f"Unknown #{tid} was seen clearly {n} times but matches nobody on the "
                                          f"student list (best match {best:.2f}).", [p.box], tid, cat, sev, wt))
        return out

    def checkin(self, obs: FrameObservation | None) -> dict | None:
        """Live check-in: who from the list is here, who is missing, who is unknown."""
        if not self.book.names:
            return None
        live = {self.book.identity(p.track_id).student_id for p in (obs.persons if obs else [])}
        rows = []
        for sid, name in sorted(self.book.names.items(), key=lambda kv: kv[1]):
            if sid in live:
                st = "here"
            elif sid in self.student_first or sid in self.verified:
                st = "away"
            else:
                st = "missing"
            v = self.verified.get(sid)
            rows.append({"student_id": sid, "name": name, "status": st,
                         "since_s": round(self.student_first[sid], 1) if sid in self.student_first else None,
                         "verified": v[0] if v else None, "verified_s": round(v[1], 1) if v else None})
        unknown = sum(1 for p in (obs.persons if obs else []) if self.book.identity(p.track_id).student_id is None)
        return {"expected": len(rows), "here": sum(r["status"] == "here" for r in rows),
                "verified": sum(r["verified"] is not None for r in rows), "phase": self.phase,
                "begun_s": round(self.begun_t, 1) if self.begun_t is not None else None,
                "seen": sum(r["status"] != "missing" for r in rows), "unknown_in_view": unknown,
                "has_photos": self.book.gallery is not None, "students": rows}

    # ------------------------------------------------------------------ scoring
    def register(self, alert_id: int, c: AlertCandidate) -> None:
        sid = self.book.identity(c.track_id).student_id if c.track_id is not None else None
        if c.type == "left_seat":
            sid = int(c.key[1:])
        self.events.append(_Ev(alert_id, c.track_id, sid, c.t, c.weight, c.type))
        for other in getattr(c, "also", []) or []:
            self.events.append(_Ev(alert_id, other, self.book.identity(other).student_id, c.t, c.weight, c.type))

    def dismiss(self, alert_id: int) -> None:
        self.dismissed.add(alert_id)

    def restore(self, alert_id: int) -> None:
        self.dismissed.discard(alert_id)

    def scores(self) -> dict[tuple[str, int], tuple[float, int]]:
        """{('s', student_id) or ('t', track_id): (score 0-100, active event count)}"""
        acc: dict[tuple[str, int], list[float]] = {}
        for e in self.events:
            if e.alert_id in self.dismissed or e.w <= 0:
                continue
            sid = e.student_id
            if sid is None and e.track_id is not None:
                sid = self.book.identity(e.track_id).student_id
            key = ("s", sid) if sid is not None else ("t", e.track_id if e.track_id is not None else -1)
            decay = math.exp(-max(0.0, self.now - e.t) / self.policy.score_decay_s)
            acc.setdefault(key, []).append(e.w * decay)
        # diminishing returns: the 5th small event matters less than the 1st, a phone always counts
        res = {}
        for k, ws in acc.items():
            ws = sorted(ws, reverse=True)
            total = sum(w * (0.85 ** i) for i, w in enumerate(ws))
            res[k] = (min(100.0, round(total, 1)), len(ws))
        return res

    def level(self, score: float) -> str:
        return "review" if score >= self.policy.review_at else "watch" if score >= self.policy.watch_at else "ok"

    def snapshot(self, obs: FrameObservation | None) -> list[dict]:
        """Everyone in the room right now, for the live panel."""
        sc = self.scores()
        rows = []
        seen: set = set()
        for p in (obs.persons if obs else []):
            ident = self.book.identity(p.track_id)
            key = ("s", ident.student_id) if ident.student_id is not None else ("t", p.track_id)
            score, n = sc.get(key, (0.0, 0))
            seen.add(key)
            g = self.gaze.g.get(p.track_id)
            rows.append({
                "track_id": p.track_id, "student_id": ident.student_id, "label": ident.label(),
                "identity": ident.source, "identity_score": round(ident.score, 2),
                "score": score, "level": self.level(score), "events": n,
                "face": p.face_visible, "phone": p.phone,
                "gaze": (g.cls if g and g.run_start is not None else "fwd"),
                "now": self.flags_now(p.track_id) + ([f"looking {g.cls}"] if g and g.run_start is not None and g.cls != "fwd"
                                                     and self.now - g.run_start >= 1.5 else []),
                "present": True, "box": [round(v) for v in p.box],
            })
        for key, (score, n) in sc.items():  # people with events who are not in view now
            if key in seen:
                continue
            label = self.book.names.get(key[1], f"Student {key[1]}") if key[0] == "s" else f"Unknown #{key[1]}"
            rows.append({"track_id": None, "student_id": key[1] if key[0] == "s" else None, "label": label,
                         "identity": "face" if key[0] == "s" else "none", "identity_score": 0, "score": score,
                         "level": self.level(score), "events": n, "face": False, "phone": False, "gaze": "fwd",
                         "present": False, "box": None})
        rows.sort(key=lambda r: (-r["score"], r["label"]))
        return rows
