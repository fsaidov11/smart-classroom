"""Attach a name to each tracked person.

Per person-track we collect face embeddings (only good ones: big enough, roughly frontal, sharp),
average them and match the average against the exam's roster gallery (students of the course).
Rules, in order of strength:

  face    >= 3 good faces, score >= accept and margin >= margin over the 2nd best student  -> locked
  seat    a new track that appears where a known student sat, before its face is seen    -> provisional
  manual  the mentor typed the name in the UI                                              -> permanent

One student can be bound to one live track only. If two tracks claim the same student the one
with the higher score keeps it and the other falls back to 'Unknown #n'. Nobody is ever named on
a weak match: wrong names on a cheating report are worse than 'Unknown'.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.vision.matcher import Gallery
from app.vision.observe import FrameObservation, PersonObs


@dataclass
class Identity:
    track_id: int
    student_id: int | None = None
    name: str | None = None
    source: str = "none"  # face | seat | manual | none
    score: float = 0.0
    locked: bool = False

    def label(self) -> str:
        return self.name or f"Unknown #{self.track_id}"


@dataclass
class _Track:
    embs: list[np.ndarray] = field(default_factory=list)
    face_crop: np.ndarray | None = None
    face_crop_px: int = 0
    last_decided_n: int = 0
    candidate: int | None = None
    streak: int = 0
    first_t: float = 0.0
    last_t: float = 0.0
    anchor: tuple[float, float] | None = None
    anchor_w: float = 0.0
    best: float = -1.0  # best roster score of the track's average face


class IdentityBook:
    def __init__(self, gallery: Gallery | None, names: dict[int, str], *, accept: float, margin: float,
                 min_faces: int, min_px: int) -> None:
        self.gallery = gallery if gallery is not None and len(gallery) else None
        self.names = names
        self.accept, self.margin, self.min_faces, self.min_px = accept, margin, min_faces, min_px
        self.ids: dict[int, Identity] = {}
        self._tr: dict[int, _Track] = {}
        self._seat: dict[int, tuple[float, float, float]] = {}  # student -> (cx, cy, box width) of last seat
        self._manual: dict[int, int] = {}  # track -> student
        self._live: set[int] = set()

    # ------------------------------------------------------------------ public
    def identity(self, track_id: int) -> Identity:
        return self.ids.setdefault(track_id, Identity(track_id))

    def set_manual(self, track_id: int, student_id: int | None) -> None:
        if student_id is None:
            self._manual.pop(track_id, None)
            self.ids[track_id] = Identity(track_id)
            self._tr.setdefault(track_id, _Track()).last_decided_n = 0
            return
        self._manual[track_id] = student_id
        self._bind(track_id, student_id, "manual", 1.0, True)

    def face_crop(self, track_id: int) -> np.ndarray | None:
        t = self._tr.get(track_id)
        return None if t is None else t.face_crop

    def faces_seen(self, track_id: int) -> tuple[int, float]:
        """(good faces collected, best roster score) for a track."""
        t = self._tr.get(track_id)
        return (0, -1.0) if t is None else (len(t.embs), t.best)

    def mean_embedding(self, track_id: int):
        t = self._tr.get(track_id)
        if t is None or not t.embs:
            return None
        m = np.mean(np.vstack(t.embs), axis=0)
        return m / max(1e-9, float(np.linalg.norm(m)))

    def live_students(self) -> dict[int, int]:
        return {i.student_id: tid for tid, i in self.ids.items() if i.student_id is not None and tid in self._live}

    # ------------------------------------------------------------------ update
    def update(self, obs: FrameObservation, frame: np.ndarray | None = None) -> None:
        live = {p.track_id for p in obs.persons}
        self._live = live
        for p in obs.persons:
            tr = self._tr.setdefault(p.track_id, _Track(first_t=obs.t))
            tr.last_t = obs.t
            w = p.box[2] - p.box[0]
            tr.anchor, tr.anchor_w = p.center, w
            if p.track_id in self._manual:
                self._bind(p.track_id, self._manual[p.track_id], "manual", 1.0, True)
            else:
                self._collect(p, tr, frame)
                self._decide(p, tr)
            ident = self.ids.get(p.track_id)
            if ident and ident.student_id is not None:
                self._seat[ident.student_id] = (p.center[0], p.center[1], w)

    def _collect(self, p: PersonObs, tr: _Track, frame: np.ndarray | None) -> None:
        if p.face_box is None:
            return
        fw = p.face_box[2] - p.face_box[0]
        if fw < self.min_px or p.face_det_score < 0.6:
            return
        if p.yaw is not None and abs(p.yaw) > 40:  # profile faces embed badly
            return
        if p.embedding is not None:
            tr.embs.append(p.embedding)
            tr.embs = tr.embs[-24:]
        if frame is not None and fw > tr.face_crop_px:
            x1, y1, x2, y2 = (int(v) for v in p.face_box)
            pad = int(0.25 * fw)
            h, w = frame.shape[:2]
            crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
            if crop.size:
                tr.face_crop, tr.face_crop_px = crop.copy(), fw

    def _decide(self, p: PersonObs, tr: _Track) -> None:
        ident = self.identity(p.track_id)
        if self.gallery is None:
            return
        n = len(tr.embs)
        if n >= self.min_faces and n - tr.last_decided_n >= 2 and not (ident.locked and ident.source == "face" and n > 8):
            tr.last_decided_n = n
            mean = np.mean(np.vstack(tr.embs), axis=0)
            mean /= max(1e-9, float(np.linalg.norm(mean)))
            scores = self.gallery.per_student_scores(mean)
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            if ranked:
                best, bs = ranked[0]
                tr.best = bs
                second = ranked[1][1] if len(ranked) > 1 else -1.0
                if bs >= self.accept and bs - second >= self.margin:
                    tr.streak = tr.streak + 1 if tr.candidate == best else 1
                    tr.candidate = best
                    if tr.streak >= 2 or bs >= self.accept + 0.15:
                        self._claim(p.track_id, best, bs)
                    return
                tr.candidate, tr.streak = None, 0
        if ident.student_id is None and n < self.min_faces:
            self._by_seat(p, tr)

    def _claim(self, track_id: int, student_id: int, score: float) -> None:
        # one student, one live track: the stronger evidence wins
        for tid, other in list(self.ids.items()):
            if tid != track_id and tid in self._live and other.student_id == student_id:
                if other.source == "manual" or (other.locked and other.score >= score):
                    return
                self.ids[tid] = Identity(tid)
        self._bind(track_id, student_id, "face", score, True)

    def _by_seat(self, p: PersonObs, tr: _Track) -> None:
        taken = self.live_students()
        w = p.box[2] - p.box[0]
        cx, cy = p.center
        for sid, (sx, sy, sw) in self._seat.items():
            if sid in taken:
                continue
            if ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5 <= 0.4 * max(w, sw) and 0.7 < w / max(1.0, sw) < 1.4:
                self._bind(p.track_id, sid, "seat", 0.0, False)
                return

    def _bind(self, track_id: int, student_id: int, source: str, score: float, locked: bool) -> None:
        self.ids[track_id] = Identity(track_id, student_id, self.names.get(student_id, f"Student {student_id}"),
                                      source, score, locked)
