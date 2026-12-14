"""Classroom activity analysis: observable indicators -> time windows -> classroom-level summary.

What is measured (and the wording used everywhere, deliberately):
  facing_front   face visible, head turned less than ~30 deg from the camera (the camera is at the
                 front of the room, so this means "oriented toward the front"), not tilted down
  head_down      face visible and pitched clearly lower than this room's typical head angle
  phone_visible  a phone detected inside/near a person's box for >= N consecutive samples
  hand_raised    wrist above the head line (needs the optional pose model; else "not measured")
  face_hidden    a person is detected but their face is not visible (turned away, occluded, ...)

What is NOT claimed: attention, engagement, understanding, boredom, motivation. These indicators
are inputs a teacher may reflect on; they are not measurements of learning.

All results are classroom-level (counts and shares). Track numbers are anonymous, reset per
run, and are never stored.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from app.vision.observe import FrameObservation

DEFAULT_PITCH = -12.0  # typical pitch for a camera mounted above the board, before data exists


@dataclass
class ActivityConfig:
    window_s: float = 60.0
    facing_front_max_yaw: float = 30.0
    head_down_pitch_drop: float = 25.0
    min_consecutive: int = 2
    min_people_for_shares: int = 1
    low_visibility_ratio: float = 0.5  # faces visible / people detected
    move_threshold: float = 0.6  # foot-point travel within a window, in person-box heights
    episode_gap: int = 1  # samples an event may drop out without ending its episode


@dataclass
class WindowSummary:
    start_s: float
    end_s: float
    samples: int
    people_median: float
    faces_visible_share: float | None  # faces visible / people, averaged over samples
    facing_front_share: float | None  # of visible faces
    head_down_share: float | None  # of visible faces
    phone_events: int  # distinct people with a phone visible for >= min_consecutive samples
    hand_raise_events: int | None  # None = not measured (no pose model)
    visibility: str  # ok | low | no_people
    notes: list[str] = field(default_factory=list)
    standing_people: int | None = None  # EXPERIMENTAL; None = not measured
    moving_people: int = 0  # EXPERIMENTAL: people whose position changed clearly
    entries: int = 0  # EXPERIMENTAL: tracks that appeared at the image edge / doorway
    exits: int = 0
    mean_person_confidence: float | None = None
    new_tracks: int = 0  # tracks confirmed in this window; >> people suggests identity switches

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class PitchBaseline:
    """The room's typical head pitch, learned from the run itself.

    A camera mounted 2 m high sees everyone looking slightly "down" (about -15 deg in our test
    video). A fixed head-down threshold would mislabel the whole room, so head-down is measured
    relative to the median of all pitches seen so far (bounded memory)."""

    def __init__(self, max_samples: int = 2000) -> None:
        self._vals: list[float] = []
        self._max = max_samples

    def add(self, pitch: float) -> None:
        self._vals.append(pitch)
        if len(self._vals) > self._max:
            self._vals = self._vals[-self._max:]

    @property
    def value(self) -> float:
        return statistics.median(self._vals) if len(self._vals) >= 10 else DEFAULT_PITCH


class _Streak:
    """Counts consecutive samples per track for an event; reports each track once per window."""

    def __init__(self, need: int) -> None:
        self.need = need
        self.run: dict[int, int] = {}
        self.fired: set[int] = set()

    def update(self, active: set[int]) -> None:
        for tid in list(self.run):
            if tid not in active:
                self.run.pop(tid)
        for tid in active:
            self.run[tid] = self.run.get(tid, 0) + 1
            if self.run[tid] >= self.need:
                self.fired.add(tid)

    def take(self) -> int:
        """Distinct people who met the streak during this window. A streak that continues into
        the next window counts there too ("visible during that window")."""
        n = len(self.fired)
        self.fired = set()
        return n


class _Episodes:
    """Start/end of each observed event per track, so reports can give durations."""

    def __init__(self, kind: str, label: str, gap: int, min_samples: int, interval_hint: float = 2.0) -> None:
        self.kind, self.label, self.gap, self.min_samples = kind, label, gap, min_samples
        self.open: dict[int, dict] = {}
        self.done: list[dict] = []

    def update(self, active: set[int], t: float) -> None:
        for tid in active:
            ep = self.open.get(tid)
            if ep is None:
                self.open[tid] = {"type": self.kind, "track": tid, "start_s": t, "end_s": t, "samples": 1,
                                  "miss": 0, "evidence": self.label}
            else:
                ep["end_s"], ep["samples"], ep["miss"] = t, ep["samples"] + 1, 0
        for tid in list(self.open):
            if tid in active:
                continue
            ep = self.open[tid]
            ep["miss"] += 1
            if ep["miss"] > self.gap:
                self._close(tid)

    def _close(self, tid: int) -> None:
        ep = self.open.pop(tid)
        if ep["samples"] >= self.min_samples:
            ep.pop("miss")
            ep["duration_s"] = round(ep["end_s"] - ep["start_s"], 1)
            self.done.append(ep)

    def flush(self) -> list[dict]:
        for tid in list(self.open):
            self._close(tid)
        return self.done


class ActivityAggregator:
    def __init__(self, cfg: ActivityConfig) -> None:
        self.cfg = cfg
        self.baseline = PitchBaseline()
        self._phone = _Streak(cfg.min_consecutive)
        self._hand = _Streak(cfg.min_consecutive)
        self._stand = _Streak(cfg.min_consecutive)
        self.episodes = {
            "phone_visible": _Episodes("phone_visible", "observed", cfg.episode_gap, cfg.min_consecutive),
            "hand_raised": _Episodes("hand_raised", "observed (pose model)", cfg.episode_gap, cfg.min_consecutive),
            "standing": _Episodes("standing", "estimated (experimental)", cfg.episode_gap, cfg.min_consecutive),
        }
        self._tracks_created_seen = 0
        self._reset(0.0)

    def _reset(self, start: float) -> None:
        self._start = start
        self._people: list[int] = []
        self._vis: list[float] = []
        self._front: list[float] = []
        self._down: list[float] = []
        self._pose_samples = 0
        self._last_t = start
        self._first_pos: dict[int, tuple[float, float, float]] = {}  # track -> (x, y, box height)
        self._moved: set[int] = set()
        self._entries = 0
        self._exits = 0
        self._conf: list[float] = []
        self._new_tracks = 0

    def add(self, obs: FrameObservation) -> WindowSummary | None:
        """Feed one sample; returns a finished window when the window length has passed."""
        out = None
        if obs.t - self._start >= self.cfg.window_s and self._people:
            out = self._close(obs.t)
        self._ingest(obs)
        return out

    def flush(self) -> WindowSummary | None:
        return self._close(self._last_t) if self._people else None

    def _ingest(self, obs: FrameObservation) -> None:
        self._last_t = obs.t
        persons = obs.persons
        self._people.append(len(persons))
        faces = [p for p in persons if p.face_visible and p.pitch is not None]
        for p in faces:
            self.baseline.add(p.pitch)
        base = self.baseline.value
        if persons:
            self._vis.append(sum(p.face_visible for p in persons) / len(persons))
        if faces:
            front = sum(abs(p.yaw) <= self.cfg.facing_front_max_yaw
                        and p.pitch >= base - self.cfg.head_down_pitch_drop for p in faces)
            down = sum(p.pitch < base - self.cfg.head_down_pitch_drop for p in faces)
            self._front.append(front / len(faces))
            self._down.append(down / len(faces))
        phones = {p.track_id for p in persons if p.phone}
        self._phone.update(phones)
        self.episodes["phone_visible"].update(phones, obs.t)
        if obs.pose_available:
            self._pose_samples += 1
            hands = {p.track_id for p in persons if p.hand_raised}
            standing = {p.track_id for p in persons if p.standing}
            self._hand.update(hands)
            self._stand.update(standing)
            self.episodes["hand_raised"].update(hands, obs.t)
            self.episodes["standing"].update(standing, obs.t)
        for p in persons:
            fx, fy = p.foot_point
            hgt = max(1.0, p.box[3] - p.box[1])
            first = self._first_pos.setdefault(p.track_id, (fx, fy, hgt))
            if ((fx - first[0]) ** 2 + (fy - first[1]) ** 2) ** 0.5 >= self.cfg.move_threshold * first[2]:
                self._moved.add(p.track_id)
            self._conf.append(p.det_score)
        self._entries += len(obs.entered)
        self._exits += len(obs.exited)
        if obs.tracks_created_total:
            self._new_tracks += max(0, obs.tracks_created_total - self._tracks_created_seen)
            self._tracks_created_seen = obs.tracks_created_total

    def _close(self, end: float) -> WindowSummary:
        mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
        people_med = statistics.median(self._people)
        vis = mean(self._vis)
        notes = []
        if people_med < self.cfg.min_people_for_shares:
            visibility = "no_people"
            notes.append("No people detected in this period.")
        elif vis is None or vis < self.cfg.low_visibility_ratio:
            visibility = "low"
            notes.append("Most faces were not visible; head-direction shares are unreliable for this period.")
        else:
            visibility = "ok"
        hand = self._hand.take() if self._pose_samples else None
        standing = self._stand.take() if self._pose_samples else None
        if self._pose_samples == 0:
            notes.append("Raised hands and standing not measured (pose model not enabled).")
        s = WindowSummary(
            start_s=round(self._start, 1), end_s=round(end, 1), samples=len(self._people),
            people_median=people_med, faces_visible_share=vis,
            facing_front_share=mean(self._front), head_down_share=mean(self._down),
            phone_events=self._phone.take(), hand_raise_events=hand, visibility=visibility, notes=notes,
            standing_people=standing, moving_people=len(self._moved), entries=self._entries, exits=self._exits,
            mean_person_confidence=mean(self._conf), new_tracks=self._new_tracks,
        )
        self._reset(end)
        return s


def summarize(windows: list[dict]) -> dict:
    """Whole-lesson summary from stored windows (only windows with usable visibility count
    toward the shares)."""
    usable = [w for w in windows if w["visibility"] == "ok"]
    avg = lambda k: round(sum(w[k] for w in usable if w[k] is not None) / max(1, sum(w[k] is not None for w in usable)), 3) if usable else None  # noqa: E731
    hand = [w["hand_raise_events"] for w in windows if w["hand_raise_events"] is not None]
    stand = [w.get("standing_people") for w in windows if w.get("standing_people") is not None]
    people = [w["people_median"] for w in windows]
    new_tracks = sum(w.get("new_tracks", 0) for w in windows)
    return {
        "windows": len(windows),
        "windows_with_good_visibility": len(usable),
        "people_median": statistics.median([w["people_median"] for w in windows]) if windows else 0,
        "facing_front_share": avg("facing_front_share"),
        "head_down_share": avg("head_down_share"),
        "phone_events": sum(w["phone_events"] for w in windows),
        "hand_raise_events": sum(hand) if hand else None,
        "standing_people_max": max(stand) if stand else None,
        "moving_people": sum(w.get("moving_people", 0) for w in windows),
        "entries": sum(w.get("entries", 0) for w in windows),
        "exits": sum(w.get("exits", 0) for w in windows),
        "people_max": max(people) if people else 0,
        # tracks created per person in view: 1.0 = every person kept one id the whole time
        "tracks_per_person": round(new_tracks / max(1, max(people)), 2) if people and new_tracks else None,
    }


INDICATOR_STATUS = {
    "people": "observed (person detector)",
    "faces_visible_share": "observed (face detector)",
    "facing_front_share": "estimated (head pose; assumes the camera is at the front)",
    "head_down_share": "estimated (head pose relative to the room's typical angle)",
    "phone_events": "observed (phone detector); a phone on a desk counts as visible",
    "hand_raise_events": "observed (pose model) when enabled, otherwise not measured",
    "standing_people": "estimated, experimental (pose model; legs are often hidden by desks, and from a high "
                       "corner camera seated students can look standing) - not validated",
    "moving_people": "estimated, experimental (tracker; a broken track counts as movement) - not validated",
    "entries / exits": "estimated, experimental (tracks appearing at the image edge or a doorway zone)",
    "behaviour rating": "estimated per student from the indicators above (see app/agents/activity/ratings.py)",
    "attention, engagement, learning": "unsupported - never inferred",
}


LIMITATIONS = [
    "These are visible indicators, not measures of attention, understanding or motivation.",
    "'Facing front' assumes the camera is mounted at the front of the room, facing the students.",
    "Head-down is relative to this room's typical head angle, learned during the lesson.",
    "People whose faces are hidden are counted as 'face not visible', never as 'not facing front'.",
    "Class shares are for the whole class. Behaviour ratings are per student (named when face photos exist): "
    "time facing the front, phone, head on the desk, talking, turned away and raised hands. They describe "
    "visible behaviour in a general class, not cheating and not understanding.",
    "Standing, movement and entries/exits are experimental estimates and have not been validated.",
]
