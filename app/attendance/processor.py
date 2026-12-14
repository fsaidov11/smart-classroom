"""Turns video frames into attendance decisions.

Two modes:

track (default for video)
    detect -> quality gate -> embed -> follow each face across frames (face track) ->
    average the track's embeddings -> match the AVERAGE against the course gallery ->
    accept / teacher review / unknown.
    Why: from a ceiling-mounted classroom camera one frame of a face rarely looks like the
    student's portal photo (single-frame similarity 0.35-0.45 on the DII recordings), but the
    average of many frames does (0.40-0.63), while impostor scores stay low (max 0.22 over 59
    tracks). The track itself is the temporal verification: a student is accepted only after
    at least `min_track_obs` observations of the same face.

frame (single photos, and the v0.2 behaviour)
    each face is matched on its own; a student needs `min_hits` accepted sightings.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from app.attendance import service
from app.db import new_session
from app.models import ClassSession, utcnow
from app.vision.engine import DetectedFace, FaceEngine
from app.vision.matcher import Decision, Gallery, MatchResult, Thresholds
from app.vision.quality import check_quality, crop_face
from app.vision.tracker import IoUTracker

log = logging.getLogger(__name__)


@dataclass
class QualityConfig:
    min_face_px: int
    min_det_score: float
    min_blur_var: float


@dataclass
class TrackConfig:
    accept: float = 0.40
    review: float = 0.28
    accept_margin: float = 0.20
    review_margin: float = 0.10
    min_obs: int = 3
    max_obs: int = 60  # embeddings kept per track (running mean uses all of them)


@dataclass
class FrameReport:
    t: float = 0.0
    faces: int = 0
    low_quality: int = 0
    accepted: list[int] = field(default_factory=list)
    newly_present: list[int] = field(default_factory=list)
    reviews: int = 0
    rejected: int = 0
    overlay: list = field(default_factory=list)  # (box, label, colour) for live view / annotated video


@dataclass
class _FaceTrack:
    id: int
    first_t: float
    last_t: float = 0.0
    n: int = 0
    emb_sum: np.ndarray | None = None
    best_crop: np.ndarray | None = None
    best_crop_score: float = -1.0
    student_id: int | None = None  # decided identity (accepted)
    label: str = ""
    colour: str = "white"
    last_match: MatchResult | None = None

    @property
    def mean(self) -> np.ndarray:
        m = self.emb_sum / max(1, self.n)
        return m / (np.linalg.norm(m) or 1.0)


class AttendanceProcessor:
    def __init__(
        self,
        session_id: int,
        engine: FaceEngine,
        gallery: Gallery,
        thresholds: Thresholds,
        quality: QualityConfig,
        min_hits: int,
        crop_dir: Path,
        names: dict[int, str] | None = None,
        mode: str = "track",
        track: TrackConfig | None = None,
        clock_start: datetime | None = None,
    ) -> None:
        self.session_id = session_id
        self.engine = engine
        self.gallery = gallery
        self.t = thresholds
        self.q = quality
        self.min_hits = max(1, min_hits)
        self.crop_dir = crop_dir
        self.names = names or {}
        self.mode = mode
        self.tc = track or TrackConfig()
        self.clock_start = clock_start  # wall-clock time of video t=0 (recordings), else None
        self._hits: dict[int, int] = {}
        self._present: set[int] = set()
        self._tracker = IoUTracker(iou_threshold=0.2, max_misses=3, max_center_shift=0.8)
        self._tracks: dict[int, _FaceTrack] = {}
        self._present_track: dict[int, int] = {}  # student -> track that made them present
        self.stats = {"tracks": 0, "tracks_accepted": 0, "tracks_review": 0, "tracks_unknown": 0}

    # ------------------------------------------------------------------ helpers
    def _when(self, t: float | None) -> datetime:
        if self.clock_start is not None and t is not None:
            return self.clock_start + timedelta(seconds=t)
        return utcnow()

    def _quality_ok(self, frame, face: DetectedFace, rep: FrameReport) -> bool:
        q = check_quality(frame, face, min_face_px=self.q.min_face_px,
                          min_det_score=self.q.min_det_score, min_blur_var=self.q.min_blur_var)
        if not q.ok:
            rep.low_quality += 1
            rep.overlay.append((face.bbox, "", "grey"))
        return q.ok

    def process_frame(self, frame: np.ndarray, t: float | None = None) -> FrameReport:
        if self.mode == "track":
            return self._process_tracked(frame, t or 0.0)
        return self._process_single(frame, t)

    # ------------------------------------------------------------------ track mode
    def _process_tracked(self, frame: np.ndarray, t: float) -> FrameReport:
        rep = FrameReport(t=t)
        faces = self.engine.detect(frame)
        rep.faces = len(faces)
        good = [f for f in faces if self._quality_ok(frame, f, rep)]
        ids = self._tracker.update([tuple(float(v) for v in f.bbox) for f in good])
        live = set(self._tracker_ids())

        decisions: list[tuple[_FaceTrack, DetectedFace]] = []
        for face, tid in zip(good, ids):
            tr = self._tracks.get(tid)
            if tr is None:
                tr = self._tracks[tid] = _FaceTrack(id=tid, first_t=t)
                self.stats["tracks"] += 1
            tr.last_t = t
            if tr.n < self.tc.max_obs:
                e = np.asarray(face.embedding, np.float32)
                tr.emb_sum = e.copy() if tr.emb_sum is None else tr.emb_sum + e
                tr.n += 1
            score = face.width * face.det_score  # keep the biggest, clearest face for review
            if score > tr.best_crop_score:
                tr.best_crop, tr.best_crop_score = crop_face(frame, face.bbox, pad=0.3), score
            decisions.append((tr, face))

        db = new_session()
        try:
            for tr, face in decisions:
                if tr.student_id is None and tr.n >= self.tc.min_obs:
                    self._decide(db, tr, t, rep, live)
                if tr.student_id is None and tr.n < self.tc.min_obs:
                    tr.label, tr.colour = f"{tr.n}/{self.tc.min_obs}", "white"
                rep.overlay.append((face.bbox, tr.label, tr.colour))
                if tr.student_id is not None:
                    rep.accepted.append(tr.student_id)
            self._bump_counters(db, rep)
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        # forget tracks the tracker has dropped (keeps memory flat over long windows)
        for tid in [k for k in self._tracks if k not in live]:
            self._tracks.pop(tid)
        return rep

    def _tracker_ids(self) -> list[int]:
        return [tr.id for tr in self._tracker.tracks]

    def _decide(self, db, tr: _FaceTrack, t: float, rep: FrameReport, live: set[int]) -> None:
        g = self.gallery.per_student_scores(tr.mean)
        if not g:
            return
        ranked = sorted(g.items(), key=lambda kv: kv[1], reverse=True)
        (sid, best), second = ranked[0], (ranked[1][1] if len(ranked) > 1 else -1.0)
        margin = best - second
        name = self.names.get(sid, "")
        if best >= self.tc.accept and margin >= self.tc.accept_margin:
            other = self._present_track.get(sid)
            if other is not None and other != tr.id and other in live:
                # Two faces visible at the same time both look like this student: a person
                # cannot be in two places, so the newer one goes to the teacher.
                m = MatchResult(Decision.review, sid, best, second, "duplicate_in_frame")
                self._review(db, tr, m, "duplicate_in_frame", t, rep)
                return
            tr.student_id, tr.label, tr.colour = sid, name, "green"
            self.stats["tracks_accepted"] += 1
            if sid not in self._present:
                if service.mark_present_auto(db, self.session_id, sid, best, self._when(t), video_time_s=t):
                    rep.newly_present.append(sid)
                self._present.add(sid)
                self._present_track[sid] = tr.id
            return
        if best >= self.tc.review and margin >= self.tc.review_margin:
            reason = "low_score" if best < self.tc.accept else "small_margin"
            self._review(db, tr, MatchResult(Decision.review, sid, best, second, reason), reason, t, rep)
            return
        tr.label, tr.colour = "unknown", "grey"
        if tr.last_match is None:
            self.stats["tracks_unknown"] += 1
        tr.last_match = MatchResult(Decision.reject, None, best, second)

    def _review(self, db, tr: _FaceTrack, m: MatchResult, reason: str, t: float, rep: FrameReport) -> None:
        tr.label, tr.colour = f"{self.names.get(m.student_id, '')}?", "amber"
        prev = tr.last_match
        if prev is None or prev.decision is not Decision.review:
            self.stats["tracks_review"] += 1
        elif prev.student_id == m.student_id and m.score <= prev.score + 0.005:
            return  # nothing new for the teacher; avoid rewriting the crop every frame
        tr.last_match = m
        if m.student_id in self._present:
            return
        path = self._save_crop(tr.best_crop) if tr.best_crop is not None else None
        if service.upsert_review(db, self.session_id, m, reason, path, embedding=tr.mean, video_time_s=t,
                                 observations=tr.n, model_name=self.engine.model_name):
            rep.reviews += 1
        elif path:
            Path(path).unlink(missing_ok=True)

    # ------------------------------------------------------------------ single-frame mode
    def _process_single(self, frame: np.ndarray, t: float | None) -> FrameReport:
        rep = FrameReport(t=t or 0.0)
        faces = self.engine.detect(frame)
        rep.faces = len(faces)

        accepted: dict[int, tuple[MatchResult, np.ndarray]] = {}
        reviews: list[tuple[MatchResult, str, np.ndarray, np.ndarray]] = []
        for face in faces:
            if not self._quality_ok(frame, face, rep):
                continue
            m = self.gallery.match(face.embedding, self.t)
            crop = crop_face(frame, face.bbox, pad=0.3)
            name = self.names.get(m.student_id, "") if m.student_id else ""
            if m.decision is Decision.accept:
                rep.overlay.append((face.bbox, name, "green"))
                prev = accepted.get(m.student_id)
                if prev is None:
                    accepted[m.student_id] = (m, crop)
                else:
                    # One person cannot be in two places in the same frame:
                    # keep the stronger match, send the weaker one to review.
                    weak, strong = sorted([prev, (m, crop)], key=lambda x: x[0].score)
                    accepted[m.student_id] = strong
                    reviews.append((weak[0], "duplicate_in_frame", weak[1], face.embedding))
            elif m.decision is Decision.review:
                rep.overlay.append((face.bbox, f"{name}?", "amber"))
                reviews.append((m, m.reason or "low_score", crop, face.embedding))
            else:
                rep.overlay.append((face.bbox, "unknown", "grey"))
                rep.rejected += 1

        db = new_session()
        try:
            for sid, (m, _crop) in accepted.items():
                rep.accepted.append(sid)
                if sid in self._present:
                    continue
                self._hits[sid] = self._hits.get(sid, 0) + 1
                if self._hits[sid] >= self.min_hits:
                    if service.mark_present_auto(db, self.session_id, sid, m.score, self._when(t), video_time_s=t):
                        rep.newly_present.append(sid)
                    self._present.add(sid)
            for m, reason, crop, emb in reviews:
                if m.student_id in self._present:
                    continue
                path = self._save_crop(crop)
                if service.upsert_review(db, self.session_id, m, reason, path, embedding=emb, video_time_s=t,
                                         observations=1, model_name=self.engine.model_name):
                    rep.reviews += 1
                elif path:
                    Path(path).unlink(missing_ok=True)
            self._bump_counters(db, rep)
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return rep

    # ------------------------------------------------------------------ shared
    def _bump_counters(self, db, rep: FrameReport) -> None:
        cs = db.get(ClassSession, self.session_id)
        cs.frames_processed += 1
        cs.faces_seen += rep.faces
        cs.faces_rejected_quality += rep.low_quality

    def _save_crop(self, crop: np.ndarray) -> str | None:
        if crop is None or crop.size == 0:
            return None
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        path = self.crop_dir / f"{uuid.uuid4().hex}.jpg"
        cv2.imwrite(str(path), crop)
        return str(path)
