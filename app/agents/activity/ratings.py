"""Behaviour ratings for general classes (lessons). Not an exam: nothing here is cheating.

An exam asks "did anyone break the rules?" and raises events. A lesson asks "how did each student take part?",
so it keeps time per student and rates it at the end:

  facing the front   face visible and turned to the board/teacher (within ~30 deg), head not far down
  head down          looking down (writing or reading): neutral, reported but never counted against anyone
  phone              phone in the hand or on the desk (hand scan, second look)
  head on the desk   head bowed far lower than the rest of the class (sleeping, resting, hiding a phone)
  talking            mouth moving (lip movement over a few seconds); discussion can be part of a lesson,
                     so it weighs little
  turned away        head turned more than 60 deg (to the back or far aside)
  hand raised        times a hand went up (counts for the student)
  standing           standing is normal in a lesson (answering at the board): reported, never counted against

Rating 0-100 = 100 - 50 x phone share - 35 x head-on-desk share - 15 x turned-away share - 10 x talking share
+ 4 per raised hand (at most +12). Good 80+, Fair 60-79, Needs attention below 60. Students seen less
than 2 minutes get no rating. These are visible behaviours, not a measure of understanding.
"""
from __future__ import annotations

import statistics

from app.vision.observe import FrameObservation
from app.vision.pose import head_bow

WEIGHTS = {"phone": 50.0, "desk": 35.0, "away": 15.0, "talking": 10.0}
HAND_BONUS, HAND_BONUS_MAX = 4.0, 12.0
MIN_SEEN_S = 120.0


def level_of(score: float | None) -> str:
    if score is None:
        return "not enough data"
    return "good" if score >= 80 else "fair" if score >= 60 else "needs attention"


class BehaviourRater:
    def __init__(self, facing_front_max_yaw: float = 30.0, head_down_pitch_drop: float = 25.0) -> None:
        self.max_yaw, self.drop = facing_front_max_yaw, head_down_pitch_drop
        self.t: dict[int, dict] = {}
        self._pitch: list[float] = []
        self._bow: list[float] = []
        self._mouth: dict[int, list[tuple[float, float]]] = {}
        self._hand_up: dict[int, bool] = {}
        self._last_t: float | None = None

    def _row(self, tid: int) -> dict:
        return self.t.setdefault(tid, {"seen_s": 0.0, "front_s": 0.0, "down_s": 0.0, "phone_s": 0.0, "desk_s": 0.0,
                                       "talking_s": 0.0, "away_s": 0.0, "standing_s": 0.0, "face_s": 0.0,
                                       "hands": 0, "first_s": None, "last_s": 0.0,
                                       "cx": 0.0, "cy": 0.0, "bw": 0.0, "n": 0})

    def add(self, obs: FrameObservation) -> None:
        dt = 1.0 if self._last_t is None else max(0.0, min(3.0, obs.t - self._last_t))
        self._last_t = obs.t
        for p in obs.persons:
            if p.pitch is not None and p.face_visible:
                self._pitch.append(p.pitch)
            hb = head_bow(p.kp) if p.kp is not None else None
            if hb is not None and p.standing is not True:
                self._bow.append(hb[0])
        self._pitch, self._bow = self._pitch[-3000:], self._bow[-3000:]
        base = statistics.median(self._pitch) if len(self._pitch) >= 10 else -12.0
        norm = statistics.median(self._bow) if len(self._bow) >= 20 else None
        for p in obs.persons:
            r = self._row(p.track_id)
            r["first_s"] = obs.t if r["first_s"] is None else r["first_s"]
            r["last_s"] = obs.t
            r["seen_s"] += dt
            r["cx"] += (p.box[0] + p.box[2]) / 2
            r["cy"] += (p.box[1] + p.box[3]) / 2
            r["bw"] += p.box[2] - p.box[0]
            r["n"] += 1
            if p.face_visible and p.pitch is not None and p.yaw is not None:
                r["face_s"] += dt
                if abs(p.yaw) <= self.max_yaw and p.pitch >= base - self.drop:
                    r["front_s"] += dt
                elif p.pitch < base - self.drop:
                    r["down_s"] += dt
                if abs(p.yaw) > 60:
                    r["away_s"] += dt
            if p.phone:
                r["phone_s"] += dt
            hb = head_bow(p.kp) if p.kp is not None else None
            if norm is not None and hb is not None and p.standing is not True and hb[0] <= norm - 0.4 and hb[0] <= 0.1:
                r["desk_s"] += dt
            if p.standing:
                r["standing_s"] += dt
            up = bool(p.hand_raised)
            if up and not self._hand_up.get(p.track_id):
                r["hands"] += 1
            self._hand_up[p.track_id] = up
            if p.mouth is not None:
                m = [x for x in self._mouth.get(p.track_id, []) if obs.t - x[0] <= 6] + [(obs.t, p.mouth)]
                self._mouth[p.track_id] = m
                vals = [v for _, v in m]
                if len(vals) >= 3:
                    mean = sum(vals) / len(vals)
                    sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
                    if sd >= 0.035 and max(vals) - min(vals) >= 0.09:
                        r["talking_s"] += dt

    def merge(self, mapping: dict[int, str]) -> dict[str, dict]:
        """Add up tracks that belong to the same student (track id -> key, e.g. 'student:12')."""
        out: dict[str, dict] = {}
        for tid, r in self.t.items():
            key = mapping.get(tid, f"track:{tid}")
            acc = out.setdefault(key, {k: (0.0 if isinstance(v, float) else 0 if isinstance(v, int) else None)
                                       for k, v in r.items()})
            for k, v in r.items():
                if k == "first_s":
                    acc[k] = v if acc[k] is None else min(acc[k], v)
                elif k == "last_s":
                    acc[k] = max(acc[k] or 0.0, v)
                else:
                    acc[k] = (acc[k] or 0) + v
        return out

    @staticmethod
    def rate(r: dict) -> dict:
        seen = r["seen_s"]
        share = lambda k: round(r[k] / seen, 3) if seen else 0.0  # noqa: E731
        face = r["face_s"]
        out = {
            "seen_min": round(seen / 60, 1),
            "facing_front_share": round(r["front_s"] / face, 3) if face >= 30 else None,
            "head_down_share": round(r["down_s"] / face, 3) if face >= 30 else None,
            "phone_min": round(r["phone_s"] / 60, 1), "phone_share": share("phone_s"),
            "head_on_desk_min": round(r["desk_s"] / 60, 1), "head_on_desk_share": share("desk_s"),
            "talking_min": round(r["talking_s"] / 60, 1), "talking_share": share("talking_s"),
            "turned_away_share": round(r["away_s"] / face, 3) if face >= 30 else 0.0,
            "hands_raised": int(r["hands"]), "standing_min": round(r["standing_s"] / 60, 1),
        }
        if seen < MIN_SEEN_S:
            out["score"], out["level"] = None, level_of(None)
            return out
        score = 100.0 - WEIGHTS["phone"] * out["phone_share"] - WEIGHTS["desk"] * out["head_on_desk_share"] \
            - WEIGHTS["away"] * (out["turned_away_share"] or 0.0) - WEIGHTS["talking"] * out["talking_share"] \
            + min(HAND_BONUS_MAX, HAND_BONUS * out["hands_raised"])
        out["score"] = round(max(0.0, min(100.0, score)))
        out["level"] = level_of(out["score"])
        return out

    def results(self, book=None) -> list[dict]:
        """One row per student (named when face recognition knows them), best rated last."""
        mapping, labels = {}, {}
        for tid in self.t:
            sid, label = None, f"Person #{tid}"
            if book is not None:
                ident = book.identity(tid)
                sid, label = ident.student_id, ident.label()
            key = f"student:{sid}" if sid is not None else f"track:{tid}"
            mapping[tid] = key
            labels[key] = (sid, label)
        # Without a name, a student whose track broke (common at 1 sample per 2 s) is still one person: tracks
        # that sat in the same seat at different times are merged.
        unnamed = sorted((tid for tid in self.t if mapping[tid].startswith("track:")), key=lambda t: self.t[t]["first_s"] or 0)
        pos = {t: [self.t[t]["cx"], self.t[t]["cy"], self.t[t]["bw"], self.t[t]["n"], self.t[t]["first_s"] or 0.0,
                   self.t[t]["last_s"]] for t in unnamed}  # copies: results() runs every minute
        seat_of: dict[int, int] = {}
        for tid in unnamed:
            r = pos[tid]
            cx, cy, bw = r[0] / max(1, r[3]), r[1] / max(1, r[3]), r[2] / max(1, r[3])
            for other in unnamed:
                if other == tid or seat_of.get(other) != other:
                    continue
                o = pos[other]
                ox, oy, ow = o[0] / max(1, o[3]), o[1] / max(1, o[3]), o[2] / max(1, o[3])
                apart_in_time = r[4] >= o[5] - 2 or r[5] <= o[4] + 2
                if apart_in_time and abs(cx - ox) + abs(cy - oy) <= 0.5 * max(bw, ow):
                    seat_of[tid] = other
                    pos[other] = [o[0] + r[0], o[1] + r[1], o[2] + r[2], o[3] + r[3], min(o[4], r[4]), max(o[5], r[5])]
                    break
            seat_of.setdefault(tid, tid)
        for tid, root in seat_of.items():
            mapping[tid] = f"track:{root}"
            labels.setdefault(f"track:{root}", (None, f"Person #{root}"))
        rows = []
        for key, r in self.merge(mapping).items():
            sid, label = labels[key]
            rows.append({"student_id": sid, "name": label, **self.rate(r)})
        rows = [x for x in rows if x["seen_min"] >= 0.5]  # passers-by
        return sorted(rows, key=lambda x: (x["score"] is None, x["score"] if x["score"] is not None else 0))
