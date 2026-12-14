"""Bulk enrollment from a folder of portal photos (ported from the original capstone project).

File names give the student:   "Surname Firstname.jpg"
  extra photos of the same student:  "Name(1).jpg", "Name (2).png", "Name NEW.jpg", "Name - Copy.jpg"
  optional student number prefix:     "2024001_Surname Firstname.jpg"
  or a CSV mapping:                    --ids ids.csv   with columns  name,student_number

Every photo must show exactly one face (rotated photos are retried). Photos of one student that
do not look alike are reported. A face that clearly matches an already-enrolled student links
to that student instead of creating a duplicate. Re-running skips photos already imported.

Usage (from the project folder):
    python -m app.attendance.portal_import Photos --dry-run
    python -m app.attendance.portal_import Photos --course CS301 --course-name "Computer Vision"
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select

from app.attendance.service import audit
from app.config import get_settings
from app.db import init_db, new_session
from app.models import Course, Enrollment, FaceEmbedding, Student
from app.vision.engine import FaceEngine, get_face_engine
from app.vision.matcher import Decision, Gallery, Thresholds

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_SIDE = 1600
_EXTRA = re.compile(r"(?:\s+new|\s*\(\d+\)|\s*-?\s*copy)+$", re.IGNORECASE)
_NUMBER = re.compile(r"^(\w+?)_(.+)$")
SAME_PERSON_MIN = 0.30  # two photos of one student below this similarity: probably not the same person


@dataclass
class Report:
    created: list[str] = field(default_factory=list)
    linked: list[str] = field(default_factory=list)
    photos_added: int = 0
    already: int = 0
    warnings: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def print(self, dry: bool) -> None:
        print(f"\n=== {'DRY RUN: nothing was saved' if dry else 'Import finished'} ===")
        print(f"New students:            {len(self.created)}")
        for x in self.created:
            print(f"  + {x}")
        print(f"Linked to existing:      {len(self.linked)}")
        for x in self.linked:
            print(f"  = {x}")
        print(f"Reference photos stored: {self.photos_added}")
        if self.already:
            print(f"Already imported:        {self.already}")
        if self.warnings:
            print(f"\nWarnings ({len(self.warnings)}), imported but worth a look:")
            for x in self.warnings:
                print(f"  ! {x}")
        if self.problems:
            print(f"\nProblems ({len(self.problems)}), NOT imported:")
            for x in self.problems:
                print(f"  x {x}")


def parse_name(path: Path) -> tuple[str | None, str]:
    """'2024001_Nazarova Malika(1).jpg' -> ('2024001', 'Nazarova Malika')."""
    # zip tools on macOS/Windows sometimes store non-ASCII letters as "#U2019" (= ’)
    stem = re.sub(r"#U([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), path.stem.strip())
    stem = _EXTRA.sub("", stem)
    m = _NUMBER.match(stem)
    number, name = (m.group(1), m.group(2)) if m and any(c.isdigit() for c in m.group(1)) else (None, stem)
    return number, " ".join(name.split())


def portal_number(name: str) -> str:
    """Stand-in student number when the portal gives none: stable and readable."""
    return "P-" + re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").upper()[:56]


def load_image(path: Path) -> np.ndarray | None:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths on Windows
    if img is None:
        return None
    longest = max(img.shape[:2])
    if longest > MAX_SIDE:
        img = cv2.resize(img, None, fx=MAX_SIDE / longest, fy=MAX_SIDE / longest, interpolation=cv2.INTER_AREA)
    return img


def embed_one(engine: FaceEngine, img: np.ndarray) -> tuple[np.ndarray | None, float, str | None, np.ndarray]:
    from app.api.admin import detect_upright

    img, faces = detect_upright(engine, img)
    if len(faces) > 1:
        # portal photos sometimes catch a tiny face in the background: keep the dominant one
        faces.sort(key=lambda f: -(f.bbox[2] - f.bbox[0]))
        if (faces[1].bbox[2] - faces[1].bbox[0]) > 0.5 * (faces[0].bbox[2] - faces[0].bbox[0]):
            return None, 0, f"{len(faces)} faces found - use a photo of only this student", img
        faces = faces[:1]
    if not faces:
        return None, 0, "no face found", img
    f = faces[0]
    if f.bbox[2] - f.bbox[0] < 60:
        return None, 0, f"face too small ({f.bbox[2] - f.bbox[0]} px)", img
    return f.embedding, f.det_score, None, img


def import_folder(folder: Path, course_code: str | None = None, course_name: str | None = None,
                  ids_csv: Path | None = None, dry_run: bool = False, engine: FaceEngine | None = None) -> Report:
    init_db()
    s = get_settings()
    engine = engine or get_face_engine()
    t = Thresholds(s.accept_threshold, s.review_threshold, s.min_margin)
    rep = Report()
    id_map = {}
    if ids_csv:
        with open(ids_csv, newline="", encoding="utf-8-sig") as fh:
            id_map = {" ".join(r["name"].split()).lower(): r["student_number"].strip() for r in csv.DictReader(fh)}

    groups: dict[str, list[Path]] = {}
    numbers: dict[str, str | None] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in PHOTO_EXT:
            num, name = parse_name(p)
            groups.setdefault(name, []).append(p)
            numbers[name] = numbers.get(name) or num
    for paths in groups.values():
        paths.sort(key=lambda p: (bool(_EXTRA.search(p.stem.strip())), p.name.lower()))

    db = new_session()
    try:
        course = None
        if course_code:
            course = db.scalar(select(Course).where(Course.code == course_code))
            if course is None:
                if not course_name:
                    raise SystemExit(f"Course '{course_code}' not found; pass --course-name to create it.")
                course = Course(code=course_code, name=course_name)
                if not dry_run:
                    db.add(course)
                    db.flush()

        known: dict[int, list[np.ndarray]] = {}
        names: dict[int, str] = {}
        for fe in db.scalars(select(FaceEmbedding).where(FaceEmbedding.model_name == engine.model_name)):
            known.setdefault(fe.student_id, []).append(np.frombuffer(fe.vector, np.float32))
        for st in db.scalars(select(Student)):
            names[st.id] = st.full_name
        imported = {Path(fe.image_path).name for fe in db.scalars(select(FaceEmbedding)) if fe.image_path}
        fake_id = -1
        total = sum(len(v) for v in groups.values())
        done = 0

        for name, paths in groups.items():
            good = []
            for p in paths:
                done += 1
                key = f"portal__{p.name}"
                if key in imported:
                    rep.already += 1
                    continue
                print(f"  [{done}/{total}] {p.name}", flush=True)
                img = load_image(p)
                if img is None:
                    rep.problems.append(f"{p.name}: cannot read the image file")
                    continue
                emb, score, problem, img = embed_one(engine, img)
                if problem:
                    rep.problems.append(f"{p.name}: {problem}")
                else:
                    good.append((p, emb, score, img, key))
            if not good:
                continue

            first = good[0]
            for p, emb, *_ in good[1:]:
                sim = float(first[1] @ emb)
                if sim < SAME_PERSON_MIN:
                    rep.warnings.append(f"{p.name} does not look much like {first[0].name} (similarity {sim:.2f}) - same person?")

            m = Gallery(known).match(first[1], t) if known else None
            number = numbers.get(name) or id_map.get(name.lower())
            existing = db.scalar(select(Student).where(Student.student_number == number)) if number else None
            if existing is None:
                existing = db.scalar(select(Student).where(Student.full_name == name))
            if existing is None and m is not None and m.decision is Decision.accept:
                existing = db.get(Student, m.student_id)
                rep.linked.append(f"'{name}' -> existing '{existing.full_name}' (face similarity {m.score:.2f})")
            elif existing is None and m is not None and m.decision is Decision.review:
                rep.warnings.append(f"'{name}' looks a bit like '{names.get(m.student_id)}' "
                                    f"(similarity {m.score:.2f}) - check they are different people")

            if existing is None:
                number = number or portal_number(name)
                if dry_run:
                    sid, fake_id = fake_id, fake_id - 1
                else:
                    st = Student(student_number=number, full_name=name, institution="portal import")
                    db.add(st)
                    db.flush()
                    sid = st.id
                    audit(db, "student.create", "student", sid, source="portal_import")
                rep.created.append(f"{name} [{number}] ({len(good)} photo{'s' if len(good) > 1 else ''})")
            else:
                sid = existing.id

            for p, emb, score, img, key in good:
                if not dry_run:
                    path = None
                    if s.keep_enrollment_images:
                        d = s.private_dir / "enrollment" / str(sid)
                        d.mkdir(parents=True, exist_ok=True)
                        path = d / key
                        shutil.copyfile(p, path)
                    db.add(FaceEmbedding(student_id=sid, vector=emb.astype(np.float32).tobytes(), dim=int(emb.shape[0]),
                                         model_name=engine.model_name, det_score=score,
                                         image_path=str(path) if path else None))
                known.setdefault(sid, []).append(emb)
                rep.photos_added += 1
            names[sid] = name
            if course is not None and not dry_run:
                if not db.scalar(select(Enrollment.id).where(Enrollment.course_id == course.id, Enrollment.student_id == sid)):
                    db.add(Enrollment(course_id=course.id, student_id=sid))
        if not dry_run:
            audit(db, "portal_import", "course", course.id if course else None, created=len(rep.created),
                  photos=rep.photos_added, problems=len(rep.problems))
            db.commit()
    finally:
        db.close()
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Enroll students from a folder of portal photos.")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--course", help="course code to enroll everyone in, e.g. CS301")
    ap.add_argument("--course-name", help="create the course with this name if it does not exist")
    ap.add_argument("--ids", type=Path, help="CSV with columns name,student_number")
    ap.add_argument("--dry-run", action="store_true", help="check photos and show what would happen")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # names like "A'dil" on a non-UTF-8 Windows console
    if not args.folder.is_dir():
        print(f"Folder not found: {args.folder}")
        return 1
    rep = import_folder(args.folder, args.course, args.course_name, args.ids, args.dry_run)
    rep.print(args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
