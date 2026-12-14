"""Exam event rules: per-frame observations -> alert candidates for human review.

Every rule needs the event to persist over several samples (temporal filtering), and each
alert repeats at most once per cooldown for the same person/place. Alerts describe what was
visible in neutral words. They never say "cheating": a supervisor decides what happened, and
a confirmed observation is still not a finding of misconduct.

Default-on rules: phone visible, more people than expected, person in a restricted zone.
Default-off rules (an institution must switch them on deliberately): repeated head turns,
close interaction between neighbours. Both have innocent explanations most of the time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.vision.observe import FrameObservation, PersonObs, person_near_phone, phone_holders
from app.vision.tracker import IoUTracker


@dataclass
class Zone:
    name: str
    x1: float  # normalised 0..1 image coordinates
    y1: float
    x2: float
    y2: float

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass
class ExamRules:
    phone_enabled: bool = True
    phone_detail: bool = False
    phone_min_samples: int = 3  # within the last phone_window samples
    phone_window: int = 5
    phone_min_score: float = 0.30

    extra_person_enabled: bool = True
    expected_people: int | None = None  # students + supervisors expected in view
    extra_person_tolerance: int = 0
    extra_person_min_samples: int = 5

    restricted_zones: list[Zone] = field(default_factory=list)
    zone_min_samples: int = 3

    head_turns_enabled: bool = False
    head_turn_yaw: float = 45.0
    head_turn_count: int = 4
    head_turn_window_s: float = 60.0

    interaction_enabled: bool = False
    interaction_distance: float = 2.5  # face centres closer than this many face widths
    interaction_min_samples: int = 5

    cooldown_s: float = 60.0
    policy: dict = field(default_factory=dict)  # ProctorPolicy overrides (gaze times, scoring)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ExamRules":
        d = dict(d or {})
        zones = [Zone(**z) for z in d.pop("restricted_zones", [])]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(restricted_zones=zones, **known)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "restricted_zones"}
        d["restricted_zones"] = [z.__dict__ for z in self.restricted_zones]
        return d


@dataclass
class AlertCandidate:
    type: str  # phone_visible | extra_person | restricted_zone | repeated_head_turns | close_interaction
    key: str  # what the cooldown applies to (person track, zone, ...)
    t: float
    confidence: float
    description: str
    boxes: list[tuple[float, float, float, float]]
    track_id: int | None = None  # which person (filled by the proctor engine)
    category: str | None = None
    severity: str | None = None
    weight: float = 0.0
    duration_s: float | None = None
    open_key: str | None = None  # events that may still be going on: closed later with a final duration
    also: list = field(default_factory=list)  # other people the same event counts for (e.g. both students talking)


class ExamRuleEngine:
    def __init__(self, rules: ExamRules) -> None:
        self.r = rules
        self._phone_hist: dict[str, list[tuple[float, float]]] = {}  # key -> recent (t, score) hits
        self._phone_tracker = IoUTracker(max_misses=rules.phone_window, max_center_shift=1.75)
        self._sample_ts: list[float] = []
        self._count_streak = 0
        self._zone_streak: dict[tuple[int, str], int] = {}
        self._turn_state: dict[int, bool] = {}
        self._turn_times: dict[int, list[float]] = {}
        self._pair_streak: dict[tuple[int, int], int] = {}
        self._last_alert: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------ helpers
    def _cooled(self, typ: str, key: str, t: float) -> bool:
        last = self._last_alert.get((typ, key))
        if last is not None and t - last < self.r.cooldown_s:
            return False
        self._last_alert[(typ, key)] = t
        return True

    @staticmethod
    def _who(p: PersonObs) -> str:
        return f"person #{p.track_id}"

    def reset_observations(self) -> None:
        """Start a new evidence window after a break in the camera feed."""
        self._phone_hist.clear()
        self._sample_ts.clear()
        self._count_streak = 0
        self._zone_streak.clear()
        self._turn_state.clear()
        self._turn_times.clear()
        self._pair_streak.clear()

    # ------------------------------------------------------------ main
    def update(self, obs: FrameObservation) -> list[AlertCandidate]:
        out: list[AlertCandidate] = []
        self._sample_ts.append(obs.t)
        self._sample_ts = self._sample_ts[-self.r.phone_window:]
        if self.r.phone_enabled:
            out += self._phones(obs)
        if self.r.extra_person_enabled and self.r.expected_people is not None:
            out += self._count(obs)
        if self.r.restricted_zones:
            out += self._zones(obs)
        if self.r.head_turns_enabled:
            out += self._head_turns(obs)
        if self.r.interaction_enabled:
            out += self._interactions(obs)
        return out

    def _phones(self, obs: FrameObservation) -> list[AlertCandidate]:
        out = []
        window_start = self._sample_ts[0]
        seen: dict[str, tuple[float, list, str]] = {}
        nearby_tracks = set()
        phones = [phone for phone in obs.phones if phone.score >= self.r.phone_min_score]
        for track, phone in zip(self._phone_tracker.update([phone.box for phone in phones]), phones):
            holders = phone_holders(phone, obs.persons)
            person = holders[0][1] if holders else None
            boxes = [phone.box]
            where = "not next to a detected person"
            if person is not None:
                nearby_tracks.add(person.track_id)
                boxes.append(person.box)
                where = f"near {self._who(person)}"
                if len(holders) > 1 and holders[1][0] - holders[0][0] < 0.15:
                    where += f" (person #{holders[1][1].track_id} sits very close; check whose hand it is)"
            seen[f"phone{track}"] = (phone.score, boxes, where)
        # Some observers supply person-level flags without individual phone boxes.
        for p in obs.persons:
            if p.track_id not in nearby_tracks and p.phone and p.phone_score >= self.r.phone_min_score:
                seen[f"t{p.track_id}"] = (p.phone_score, [p.box], f"near {self._who(p)}")
        for key, (score, boxes, where) in seen.items():
            box = boxes[0]
            hist = [h for h in self._phone_hist.get(key, []) if h[0] >= window_start] + [(obs.t, score)]
            self._phone_hist[key] = hist
            if len(hist) >= self.r.phone_min_samples and self._cooled("phone_visible", key, obs.t):
                conf = sum(s for _, s in hist) / len(hist)
                area = obs.area_name(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
                out.append(AlertCandidate(
                    "phone_visible", key, obs.t, round(conf, 3),
                    f"A mobile phone was visible {where} ({area} of the image) in {len(hist)} of the last "
                    f"{len(self._sample_ts)} samples.", boxes))
        for key in list(self._phone_hist):
            if key not in seen:
                hist = [h for h in self._phone_hist[key] if h[0] >= window_start]
                if hist:
                    self._phone_hist[key] = hist
                else:
                    del self._phone_hist[key]
        for key, alerted in list(self._last_alert.items()):
            if key[0] == "phone_visible" and obs.t - alerted >= self.r.cooldown_s:
                del self._last_alert[key]
        return out

    def _count(self, obs: FrameObservation) -> list[AlertCandidate]:
        limit = self.r.expected_people + self.r.extra_person_tolerance
        n = len(obs.persons)
        self._count_streak = self._count_streak + 1 if n > limit else 0
        if self._count_streak >= self.r.extra_person_min_samples and self._cooled("extra_person", "room", obs.t):
            conf = sum(p.det_score for p in obs.persons) / max(1, n)
            return [AlertCandidate(
                "extra_person", "room", obs.t, round(conf, 3),
                f"{n} people were visible for {self._count_streak} consecutive samples; "
                f"the session expects at most {limit}.", [p.box for p in obs.persons])]
        return []

    def _zones(self, obs: FrameObservation) -> list[AlertCandidate]:
        out, active = [], set()
        for p in obs.persons:
            fx, fy = p.foot_point
            for z in self.r.restricted_zones:
                if z.contains(fx / obs.width, fy / obs.height):
                    k = (p.track_id, z.name)
                    active.add(k)
                    self._zone_streak[k] = self._zone_streak.get(k, 0) + 1
                    if self._zone_streak[k] >= self.r.zone_min_samples and self._cooled(
                            "restricted_zone", f"t{p.track_id}:{z.name}", obs.t):
                        out.append(AlertCandidate(
                            "restricted_zone", f"t{p.track_id}:{z.name}", obs.t, round(p.det_score, 3),
                            f"{self._who(p).capitalize()} was inside the restricted area '{z.name}' "
                            f"for {self._zone_streak[k]} consecutive samples.", [p.box]))
        self._zone_streak = {k: v for k, v in self._zone_streak.items() if k in active}
        return out

    def _head_turns(self, obs: FrameObservation) -> list[AlertCandidate]:
        out = []
        for p in obs.persons:
            if p.yaw is None:
                continue
            turned = abs(p.yaw) >= self.r.head_turn_yaw
            was = self._turn_state.get(p.track_id, False)
            self._turn_state[p.track_id] = turned
            if turned and not was:  # count the start of each turn, not every turned sample
                times = [x for x in self._turn_times.get(p.track_id, []) if obs.t - x <= self.r.head_turn_window_s]
                times.append(obs.t)
                self._turn_times[p.track_id] = times
                if len(times) >= self.r.head_turn_count and self._cooled("repeated_head_turns", f"t{p.track_id}", obs.t):
                    out.append(AlertCandidate(
                        "repeated_head_turns", f"t{p.track_id}", obs.t, 0.5,
                        f"{self._who(p).capitalize()} turned their head more than {self.r.head_turn_yaw:.0f} degrees "
                        f"{len(times)} times within {self.r.head_turn_window_s:.0f} s.", [p.box]))
        return out

    def _interactions(self, obs: FrameObservation) -> list[AlertCandidate]:
        out, active = [], set()
        faces = [p for p in obs.persons if p.face_visible and p.yaw is not None]
        for i, a in enumerate(faces):
            for b in faces[i + 1:]:
                fa, fb = a.face_box, b.face_box
                wa, wb = fa[2] - fa[0], fb[2] - fb[0]
                ca, cb = ((fa[0] + fa[2]) / 2, (fa[1] + fa[3]) / 2), ((fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2)
                dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
                if dist > self.r.interaction_distance * (wa + wb) / 2:
                    continue
                left, right = (a, b) if ca[0] < cb[0] else (b, a)
                # InsightFace yaw sign, verified on the test video (docs/model_benchmark.md):
                # negative = head turned toward the image's LEFT, positive = toward the RIGHT.
                # Facing each other: the person on the left turns right, the one on the right turns left.
                if left.yaw > 20 and right.yaw < -20:
                    k = tuple(sorted((a.track_id, b.track_id)))
                    active.add(k)
                    self._pair_streak[k] = self._pair_streak.get(k, 0) + 1
                    if self._pair_streak[k] >= self.r.interaction_min_samples and self._cooled(
                            "close_interaction", f"t{k[0]}-t{k[1]}", obs.t):
                        out.append(AlertCandidate(
                            "close_interaction", f"t{k[0]}-t{k[1]}", obs.t, 0.5,
                            f"Persons #{k[0]} and #{k[1]} were close together with heads turned toward each "
                            f"other for {self._pair_streak[k]} consecutive samples.", [a.box, b.box]))
        self._pair_streak = {k: v for k, v in self._pair_streak.items() if k in active}
        return out
