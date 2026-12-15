"""Lightweight multi-person tracker (IoU + centre distance, greedy matching).

Gives each detected person a temporary number (#1, #2, ...) that stays stable while they are
visible, so rules can say "the same person for 5 seconds". Track numbers are anonymous and
reset for every run: no identity, no face recognition. For seated classrooms sampled at
1-2 frames per second this is sufficient; ByteTrack is the upgrade path for crowded halls.
"""
from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]


def _inside_frac(a: Box, b: Box) -> float:
    """Share of box a that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: Box
    hits: int = 1
    misses: int = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.25, max_misses: int = 4, max_center_shift: float = 0.6) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.max_center_shift = max_center_shift  # as a fraction of the box width
        self.tracks: list[Track] = []
        self._next_id = 1

    def _affinity(self, t: Track, b: Box) -> float:
        v = iou(t.box, b)
        if v >= self.iou_threshold:
            return v
        # Low frame rates: a person who moved a little may not overlap much. Fall back to the
        # centre distance, scaled by box width, for similar-sized boxes.
        tw, bw = t.box[2] - t.box[0], b[2] - b[0]
        if tw <= 0 or bw <= 0 or not (0.6 < bw / tw < 1.6):
            return 0.0
        tc = ((t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2)
        bc = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        d = ((tc[0] - bc[0]) ** 2 + (tc[1] - bc[1]) ** 2) ** 0.5 / tw
        return 0.01 if d <= self.max_center_shift else 0.0

    def update(self, boxes: list[Box]) -> list[int]:
        """Assign a track id to each box (same order). Unmatched boxes start new tracks."""
        pairs = sorted(
            ((self._affinity(t, b), ti, bi) for ti, t in enumerate(self.tracks) for bi, b in enumerate(boxes)),
            reverse=True,
        )
        assigned: dict[int, int] = {}
        used_tracks: set[int] = set()
        for aff, ti, bi in pairs:
            if aff <= 0:
                break
            if ti in used_tracks or bi in assigned:
                continue
            used_tracks.add(ti)
            assigned[bi] = ti
        ids = []
        for bi, b in enumerate(boxes):
            if bi in assigned:
                t = self.tracks[assigned[bi]]
                t.box, t.hits, t.misses = b, t.hits + 1, 0
            else:
                t = Track(self._next_id, b)
                self._next_id += 1
                self.tracks.append(t)
                used_tracks.add(len(self.tracks) - 1)
            ids.append(t.id)
        for ti, t in enumerate(self.tracks):
            if ti not in used_tracks:
                t.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return ids


# ---------------------------------------------------------------------------------------------
@dataclass
class ByteTrack:
    id: int
    box: Box
    score: float
    vx: float = 0.0  # box-centre velocity per sample (pixels)
    vy: float = 0.0
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    first_seen: float = 0.0
    last_seen: float = 0.0
    birth_box: Box | None = None
    weak: bool = False  # born from a weak detection (a student slumped on the desk scores ~0.45)
    verified: bool = False  # a weak track counts only once a face or a head-and-shoulders pose is seen

    def predicted(self) -> Box:
        x1, y1, x2, y2 = self.box
        return (x1 + self.vx, y1 + self.vy, x2 + self.vx, y2 + self.vy)


class ByteTracker:
    """ByteTrack-style multi-person tracker (Zhang et al., ECCV 2022), simplified for 1-2 samples
    per second of seated classrooms. Pure Python, no extra dependency.

    1. Predict each track with constant velocity (damped).
    2. Match HIGH-confidence detections to tracks by IoU (greedy, best pairs first), with a
       centre-distance fallback for slow sampling.
    3. Match remaining tracks to LOW-confidence detections (partly hidden students) - this keeps
       identities through occlusion instead of dropping the track.
    4. Unmatched high-confidence detections start TENTATIVE tracks; a track is confirmed after
       `confirm_hits` hits, so single-frame false detections never get an ID.
    5. Lost tracks are kept for `max_misses` samples (temporary disappearance) before removal.

    `update` returns the track id for every detection that belongs to a confirmed track, None for
    detections that are dropped (unmatched low-confidence) or still tentative.
    """

    def __init__(self, high: float = 0.5, low: float = 0.2, iou_high: float = 0.2, iou_low: float = 0.3,
                 confirm_hits: int = 2, max_misses: int = 10, max_center_shift: float = 0.6,
                 weak_birth: float = 0.35, weak_confirm_hits: int = 6) -> None:
        self.high, self.low = high, low
        # A weak detection that stays put for weak_confirm_hits samples (3 s at 2/s) also becomes a track:
        # a student lying on the desk next to a phone (room 404, 14 Dec) was never tracked at 0.45.
        self.weak_birth, self.weak_confirm_hits = weak_birth, weak_confirm_hits
        self.iou_high, self.iou_low = iou_high, iou_low
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.max_center_shift = max_center_shift
        self.tracks: list[ByteTrack] = []
        self.removed: list[ByteTrack] = []  # confirmed tracks dropped since the last call
        self._next_id = 1
        self.created = 0

    def _aff(self, t: ByteTrack, b: Box, iou_min: float) -> float:
        p = t.predicted()
        v = iou(p, b)
        if v >= iou_min:
            return v
        ph_ = p[3] - p[1]
        if (_inside_frac(b, p) >= 0.45 and p[0] <= (b[0] + b[2]) / 2 <= p[2] and abs(b[1] - p[1]) <= 0.12 * ph_
                and b[3] <= p[1] + 0.6 * ph_):
            return 0.02  # only the upper body was found this time (bent over the desk): same person
        tw, bw = p[2] - p[0], b[2] - b[0]
        if tw <= 0 or bw <= 0 or not (0.6 < bw / tw < 1.6):
            return 0.0
        d = (((p[0] + p[2]) - (b[0] + b[2])) ** 2 + ((p[1] + p[3]) - (b[1] + b[3])) ** 2) ** 0.5 / 2 / tw
        return 0.01 if d <= self.max_center_shift else 0.0

    def _match(self, tracks: list[int], dets: list[int], boxes: list[Box], iou_min: float) -> dict[int, int]:
        pairs = sorted(((self._aff(self.tracks[ti], boxes[di], iou_min), ti, di) for ti in tracks for di in dets),
                       reverse=True)
        out, used_t, used_d = {}, set(), set()
        for a, ti, di in pairs:
            if a <= 0:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            out[di] = ti
        return out

    def _hit(self, t: ByteTrack, b: Box, score: float, now: float) -> None:
        ocx, ocy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
        ncx, ncy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        steps = t.misses + 1
        t.vx = 0.5 * t.vx + 0.5 * (ncx - ocx) / steps
        t.vy = 0.5 * t.vy + 0.5 * (ncy - ocy) / steps
        t.box, t.score, t.misses, t.last_seen = b, score, 0, now
        t.hits += 1
        if not t.confirmed and t.hits >= (self.weak_confirm_hits if t.weak else self.confirm_hits):
            t.confirmed = True
            self.created += 1

    def update(self, boxes: list[Box], scores: list[float], now: float = 0.0) -> list[int | None]:
        self.removed = []
        hi = [i for i, s in enumerate(scores) if s >= self.high]
        lo = [i for i, s in enumerate(scores) if self.low <= s < self.high]
        all_t = list(range(len(self.tracks)))
        m1 = self._match(all_t, hi, boxes, self.iou_high)
        left_t = [ti for ti in all_t if ti not in m1.values()]
        m2 = self._match(left_t, lo, boxes, self.iou_low)
        ids: list[int | None] = [None] * len(boxes)
        matched_t = set()
        for di, ti in {**m1, **m2}.items():
            t = self.tracks[ti]
            self._hit(t, boxes[di], scores[di], now)
            matched_t.add(ti)
            ids[di] = t.id if t.confirmed else None
        for ti, t in enumerate(self.tracks):
            if ti not in matched_t:
                t.misses += 1
                t.vx *= 0.5
                t.vy *= 0.5
        for di in hi:
            if di not in m1:
                t = ByteTrack(self._next_id, boxes[di], scores[di], first_seen=now, last_seen=now, birth_box=boxes[di])
                t.confirmed = self.confirm_hits <= 1
                self._next_id += 1
                self.tracks.append(t)
                if t.confirmed:
                    ids[di] = t.id
                    self.created += 1
        if self.weak_birth < self.high:
            for di in lo:
                if di not in m2 and scores[di] >= self.weak_birth and not any(
                        iou(t.box, boxes[di]) > 0.3 for t in self.tracks):
                    self.tracks.append(ByteTrack(self._next_id, boxes[di], scores[di], first_seen=now, last_seen=now,
                                                 birth_box=boxes[di], weak=True))
                    self._next_id += 1
        keep = []
        for t in self.tracks:
            if t.misses > self.max_misses or (not t.confirmed and t.misses > (0 if t.weak else 1)):
                if t.confirmed:
                    self.removed.append(t)
            else:
                keep.append(t)
        self.tracks = keep
        return ids

    def active(self) -> list[ByteTrack]:
        return [t for t in self.tracks if t.confirmed]
