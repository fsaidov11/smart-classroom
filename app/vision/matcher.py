"""Match a face embedding against the students enrolled in ONE session.

Restricting the gallery to the course's enrolled students (tens to a few
hundred people) keeps matching accurate and fast. In-memory numpy is ample at
this size; pgvector only becomes worthwhile for institution-wide search.

Decision rule
-------------
score  = best cosine similarity to any of a student's reference embeddings
margin = score - best score of any *other* student

  score >= accept and margin >= min_margin  -> ACCEPT  (auto attendance)
  score >= review                           -> REVIEW  (teacher decides)
  otherwise                                 -> REJECT  (unknown / not enrolled)
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np


class Decision(str, enum.Enum):
    accept = "accept"
    review = "review"
    reject = "reject"


@dataclass(frozen=True)
class MatchResult:
    decision: Decision
    student_id: int | None
    score: float
    second_score: float
    reason: str | None = None  # why a non-accept happened


@dataclass(frozen=True)
class Thresholds:
    accept: float
    review: float
    min_margin: float

    def __post_init__(self) -> None:
        if not (-1.0 <= self.review <= self.accept <= 1.0):
            raise ValueError("thresholds must satisfy -1 <= review <= accept <= 1")


class Gallery:
    def __init__(self, embeddings: dict[int, list[np.ndarray]]) -> None:
        """embeddings: student_id -> list of L2-normalised vectors."""
        rows, owners = [], []
        for sid, vecs in embeddings.items():
            for v in vecs:
                rows.append(np.asarray(v, dtype=np.float32).ravel())
                owners.append(sid)
        self.student_ids = sorted(set(owners))
        self._owners = np.asarray(owners, dtype=np.int64)
        self._matrix = np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.student_ids)

    def per_student_scores(self, embedding: np.ndarray) -> dict[int, float]:
        if not len(self):
            return {}
        e = np.asarray(embedding, dtype=np.float32).ravel()
        if e.shape[0] != self._matrix.shape[1]:
            raise ValueError(f"embedding dim {e.shape[0]} != gallery dim {self._matrix.shape[1]}")
        sims = self._matrix @ e
        scores: dict[int, float] = {}
        for owner, sim in zip(self._owners.tolist(), sims.tolist()):
            if sim > scores.get(owner, -2.0):
                scores[owner] = sim
        return scores

    def match(self, embedding: np.ndarray, t: Thresholds) -> MatchResult:
        scores = self.per_student_scores(embedding)
        if not scores:
            return MatchResult(Decision.reject, None, -1.0, -1.0, "empty_gallery")
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_id, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0

        if best >= t.accept:
            if best - second >= t.min_margin:
                return MatchResult(Decision.accept, best_id, best, second)
            return MatchResult(Decision.review, best_id, best, second, "small_margin")
        if best >= t.review:
            return MatchResult(Decision.review, best_id, best, second, "low_score")
        return MatchResult(Decision.reject, None, best, second, "below_review_threshold")
