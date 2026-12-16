"""Head-direction dwell analysis: how long did someone look aside, and towards whom.

Head yaw/pitch come from the face landmarks (InsightFace 3D-68). They are measured against the
person's OWN usual direction (median of their recent samples), because the camera is rarely
straight in front of everyone: a student sitting at the edge of the picture looks "turned" even
when facing the paper. Short glances are ignored; a look counts only when it lasts.
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field

from app.agents.exam.rules import AlertCandidate
from app.proctor.policy import EVENT_TYPES, ProctorPolicy
from app.vision.observe import FrameObservation, PersonObs

FWD, LEFT, RIGHT, BACK = "fwd", "left", "right", "back"


@dataclass
class _G:
    yaw_hist: deque = field(default_factory=lambda: deque(maxlen=240))
    pit_hist: deque = field(default_factory=lambda: deque(maxlen=240))
    recent: deque = field(default_factory=lambda: deque(maxlen=3))
    cls: str = FWD
    run_start: float | None = None
    run_last: float = 0.0
    run_n: int = 0
    run_down: int = 0
    fired: bool = False
    open_key: str | None = None
    glances: list = field(default_factory=list)  # (t_end, side)
    last_target: str | None = None
    target_tid: int | None = None
    n: int = 0  # measured samples so far
    first_t: float | None = None
    last_fire: dict = field(default_factory=dict)  # event type -> t


class GazeAnalyzer:
    WARMUP = 8  # at least this many samples AND WARMUP_S seconds to learn a person's usual direction
    WARMUP_S = 10.0
    COOLDOWN_S = 90.0  # the same gaze event for the same person at most once per 90 s
    MIN_FACE_PX = 24  # head pose on smaller faces is noise

    def __init__(self, pol: ProctorPolicy) -> None:
        self.pol = pol
        self.g: dict[int, _G] = {}

    def reset(self) -> None:
        self.g.clear()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _baseline(hist: deque, fallback: float) -> float:
        return statistics.median(hist) if len(hist) >= 12 else fallback

    def _classify(self, dy: float) -> str:
        a = abs(dy)
        if a >= self.pol.back_yaw_deg:
            return BACK
        if a >= self.pol.side_yaw_deg:
            return RIGHT if dy > 0 else LEFT
        return FWD

    @staticmethod
    def target_of(p: PersonObs, side: str, obs: FrameObservation):
        """The nearest person on that side of the image, or None."""
        w = p.box[2] - p.box[0]
        best, best_d = None, 1e9
        for q in obs.persons:
            if q.track_id == p.track_id:
                continue
            dx = q.center[0] - p.center[0]
            if (side == RIGHT and dx <= 0.2 * w) or (side == LEFT and dx >= -0.2 * w):
                continue
            ph, qh = p.box[3] - p.box[1], q.box[3] - q.box[1]
            if max(ph, qh) > 1.8 * max(1.0, min(ph, qh)) or abs(q.center[1] - p.center[1]) > 0.8 * max(ph, qh):
                continue  # not a neighbour: nearer to or farther from the camera, another row
            d = (dx * dx + (1.6 * abs(q.center[1] - p.center[1])) ** 2) ** 0.5
            if d < best_d and abs(dx) <= 3.0 * w:
                best, best_d = q, d
        return best

    @staticmethod
    def _target(p: PersonObs, side: str, obs: FrameObservation, name_of) -> str | None:
        """The nearest person on that side of the image (their name if known)."""
        w = p.box[2] - p.box[0]
        best, best_d = None, 1e9
        for q in obs.persons:
            if q.track_id == p.track_id:
                continue
            dx = q.center[0] - p.center[0]
            if (side == RIGHT and dx <= 0.2 * w) or (side == LEFT and dx >= -0.2 * w):
                continue
            dy = abs(q.center[1] - p.center[1])
            d = (dx * dx + (1.6 * dy) ** 2) ** 0.5
            if d < best_d and abs(dx) <= 4.0 * w:
                best, best_d = q, d
        return None if best is None else name_of(best.track_id)

    def _cand(self, typ: str, p: PersonObs, t: float, conf: float, text: str, dur: float, open_key=None):
        cat, sev, wt, _ = EVENT_TYPES[typ]
        return AlertCandidate(typ, f"t{p.track_id}", t, conf, text, [p.box], p.track_id, cat, sev, wt, dur, open_key)

    # ---------------------------------------------------------------- main
    def update(self, obs: FrameObservation, name_of) -> tuple[list[AlertCandidate], list[tuple[str, float]]]:
        """Returns (new events, [(open_key, final_duration_s)] for events that just ended)."""
        pol = self.pol
        out: list[AlertCandidate] = []
        closed: list[tuple[str, float]] = []
        def ok(p):
            return (p.yaw is not None and p.pitch is not None and p.face_box is not None
                    and p.face_box[2] - p.face_box[0] >= self.MIN_FACE_PX and (p.face_det_score or 0.6) >= 0.5)
        measured = [p for p in obs.persons if ok(p)]
        live = {p.track_id for p in obs.persons}
        # The class's usual direction (paper exams: everyone faces the board). A student who sits turned to a
        # neighbour the whole exam has that as "his own usual", and his own baseline would never see it
        # (room 403, 15 Dec: one student at -70 deg all exam while the class faced -35 deg).
        room = self.__dict__.setdefault("_room_yaw", deque(maxlen=1500))
        for p in measured:
            room.append((obs.t, p.track_id, p.yaw))
        while room and obs.t - room[0][0] > 90:
            room.popleft()
        room_med = None
        if getattr(pol, "exam_type", "paper") != "pc_lab" and len(room) >= 30 and len({x[1] for x in room}) >= 3:
            room_med = statistics.median(x[2] for x in room)
        for p in obs.persons:
            g = self.g.setdefault(p.track_id, _G())
            if not ok(p):
                self._maybe_close(g, obs.t, closed, p, out, name_of, missing=True)
                continue
            # The usual direction is the median of ALL of this person's recent samples: looks aside are the
            # minority, so they barely move it. In a computer lab everyone faces a different screen, so the
            # room's average direction means nothing for one person.
            g.yaw_hist.append(p.yaw)
            g.pit_hist.append(p.pitch)
            g.n += 1
            g.first_t = obs.t if g.first_t is None else g.first_t
            if g.n < self.WARMUP or obs.t - g.first_t < self.WARMUP_S:
                continue
            by, bp = statistics.median(g.yaw_hist), statistics.median(g.pit_hist)
            if room_med is not None and abs(by - room_med) > 20:
                by = room_med  # turned away from the class all along: measure against the class
            g.recent.append((p.yaw - by, p.pitch - bp))
            dy = statistics.median(x[0] for x in g.recent)
            dp = statistics.median(x[1] for x in g.recent)
            cls = self._classify(dy)
            self._step(g, p, cls, dp, obs, name_of, out, closed)
        for tid in list(self.g):  # people that vanished: close their open looks
            if tid not in live and self.g[tid].open_key and obs.t - self.g[tid].run_last > pol.gaze_gap_tolerance_s:
                g = self.g[tid]
                closed.append((g.open_key, round(g.run_last - g.run_start, 1)))
                g.open_key, g.run_start, g.cls, g.fired = None, None, FWD, False
        return out, closed

    def _maybe_close(self, g: _G, t: float, closed, p, out, name_of, missing=False) -> None:
        if g.run_start is not None and t - g.run_last > self.pol.gaze_gap_tolerance_s:
            self._end_run(g, p, t, closed, out)

    def _end_run(self, g: _G, p: PersonObs, t: float, closed, out) -> None:
        dur = g.run_last - g.run_start
        if g.open_key:
            closed.append((g.open_key, round(dur, 1)))
        elif g.cls in (LEFT, RIGHT) and self.pol.glance_min_s <= dur < self.pol.gaze_dwell_s:
            g.glances.append((g.run_last, g.cls))
            g.glances = [x for x in g.glances if t - x[0] <= self.pol.glance_window_s]
            same = [x for x in g.glances if x[1] == g.cls]
            if len(same) >= self.pol.glance_count and t - g.last_fire.get("gaze_repeated", -1e9) >= self.COOLDOWN_S:
                g.last_fire["gaze_repeated"] = t
                g.glances = [x for x in g.glances if x[1] != g.cls]
                side = "left" if g.cls == LEFT else "right"
                tgt = g.last_target
                out.append(self._cand(
                    "gaze_repeated", p, t, 0.55,
                    f"Looked to the {side}{' (towards ' + tgt + ')' if tgt else ''} {len(same)} times within "
                    f"{self.pol.glance_window_s:.0f} s (each glance short).", dur))
        g.cls, g.run_start, g.open_key, g.fired = FWD, None, None, False
        g.run_n = g.run_down = 0

    def _step(self, g: _G, p: PersonObs, cls: str, dp: float, obs, name_of, out, closed) -> None:
        pol, t = self.pol, obs.t
        if cls == g.cls and g.run_start is not None:
            g.run_last, g.run_n = t, g.run_n + 1
            g.run_down += 1 if dp <= -10 else 0
        else:
            if g.run_start is not None:
                if cls == FWD and t - g.run_last <= pol.gaze_gap_tolerance_s and g.cls != FWD:
                    return  # one calm sample inside a look does not end it
                self._end_run(g, p, t, closed, out)
            if cls == FWD:
                return
            g.cls, g.run_start, g.run_last, g.run_n, g.run_down, g.fired = cls, t, t, 1, 1 if dp <= -10 else 0, False
        dur = g.run_last - g.run_start
        if g.fired or cls == FWD:
            return
        down = g.run_down >= 0.5 * g.run_n
        if cls in (LEFT, RIGHT):
            q = self.target_of(p, cls, obs)
            g.target_tid = q.track_id if q is not None else None
            tgt = name_of(q.track_id) if q is not None else None
            g.last_target = tgt
            side = "left" if cls == LEFT else "right"
            where = f" towards {tgt}" if tgt else f" to the {side}"
            if down and dur >= pol.gaze_down_side_dwell_s:
                typ, text = "gaze_aside_down", f"Looked aside and down{where}, a neighbour's desk or lap, for {dur:.0f} s or more."
            elif dur >= pol.gaze_dwell_s:
                typ, text = "gaze_aside", f"Looked aside{where} for {dur:.0f} s or more."
            else:
                return
        elif cls == BACK and dur >= pol.back_dwell_s:
            typ, text = "looking_behind", f"Turned the head to look behind for {dur:.0f} s or more."
        else:
            return
        g.fired = True
        if t - g.last_fire.get(typ, -1e9) < self.COOLDOWN_S:
            return  # still the same episode as far as the mentor is concerned
        g.last_fire[typ] = t
        g.open_key = f"gaze:{p.track_id}:{t:.1f}"
        out.append(self._cand(typ, p, t, round(min(0.95, 0.5 + 0.05 * dur), 2), text, dur, g.open_key))
