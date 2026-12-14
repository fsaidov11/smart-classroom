"""Photo batch import with an administrator review step (web workflow).

1. stage_batch(): uploaded photos are saved into a private staging folder and checked one by
   one: readable? exactly one clear face? large and sharp enough? the same file / photo twice?
   already enrolled? The file name only PROPOSES a student ("Surname Firstname(2).jpg"); a face
   that strongly matches an enrolled student proposes that student instead.
2. The administrator looks at every photo and its proposal and decides per photo:
   new student / add to existing student / skip.
3. confirm_batch() stores only what the administrator confirmed (embeddings, a private copy of
   the photo if SC_KEEP_ENROLLMENT_IMAGES), enrolls into the chosen course, deletes the staging
   folder and writes an audit entry. Nothing is enrolled before confirmation.

The command-line importer (portal_import.py) stays available for trusted bulk loads.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.attendance.portal_import import MAX_SIDE, PHOTO_EXT, SAME_PERSON_MIN, parse_name, portal_number
from app.attendance.service import audit
from app.config import get_settings
from app.models import Course, Enrollment, FaceEmbedding, Student
from app.vision.matcher import Gallery
from app.vision.quality import check_quality

MIN_FACE_PX = 60
DUPLICATE_PHOTO_SIM = 0.97  # same picture re-saved / re-compressed, not just the same person
BATCH_MAX_AGE_S = 24 * 3600
USABLE = {"ok", "multiple_faces"}


class ImportError_(Exception):
    pass


def batches_dir() -> Path:
    return get_settings().private_dir / "import_batches"


def _batch_dir(batch_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", batch_id or ""):
        raise ImportError_("invalid batch id")
    d = batches_dir() / batch_id
    if not (d / "batch.json").exists():
        raise ImportError_("import batch not found (it may have expired or been confirmed already)")
    return d


def purge_old_batches(max_age_s: int = BATCH_MAX_AGE_S) -> int:
    n = 0
    root = batches_dir()
    if not root.exists():
        return 0
    for d in root.iterdir():
        if d.is_dir() and time.time() - d.stat().st_mtime > max_age_s:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


def _decode(raw: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    longest = max(img.shape[:2])
    if longest > MAX_SIDE:
        img = cv2.resize(img, None, fx=MAX_SIDE / longest, fy=MAX_SIDE / longest, interpolation=cv2.INTER_AREA)
    return img


def _analyse(engine, img: np.ndarray) -> dict:
    """One photo -> status, notes, and the embedding of the face that would be enrolled."""
    from app.api.admin import detect_upright

    img, faces = detect_upright(engine, img)
    if not faces:
        return {"status": "no_face", "notes": ["no face found"], "embedding": None}
    notes = []
    status = "ok"
    faces.sort(key=lambda f: -(f.bbox[2] - f.bbox[0]))
    if len(faces) > 1:
        w0, w1 = faces[0].bbox[2] - faces[0].bbox[0], faces[1].bbox[2] - faces[1].bbox[0]
        if w1 > 0.5 * w0:
            return {"status": "multiple_faces_ambiguous", "faces": len(faces), "embedding": None,
                    "notes": [f"{len(faces)} faces of similar size - use a photo of only this student"]}
        status = "multiple_faces"
        notes.append(f"{len(faces)} faces found; the largest one would be used - check it is the student")
    f = faces[0]
    q = check_quality(img, f, min_face_px=MIN_FACE_PX, min_det_score=0.6, min_blur_var=get_settings().min_blur_var)
    if q.reason == "too_small":
        return {"status": "too_small", "face_px": q.face_px, "embedding": None,
                "notes": [f"face too small ({q.face_px} px, need {MIN_FACE_PX})"]}
    if not q.ok:
        notes.append(f"quality: {q.reason.replace('_', ' ')} (sharpness {q.blur_var:.0f})")
    return {"status": status, "faces": len(faces), "face_px": q.face_px, "det_score": round(float(f.det_score), 3),
            "notes": notes, "embedding": f.embedding.astype(np.float32), "bbox": [int(v) for v in f.bbox]}


def stage_batch(db: Session, files: list[tuple[str, bytes]], engine) -> dict:
    """Save and check uploaded photos. Returns the batch (proposals only, nothing enrolled)."""
    s = get_settings()
    purge_old_batches()
    batch_id = uuid.uuid4().hex
    d = batches_dir() / batch_id
    d.mkdir(parents=True)

    known: dict[int, list[np.ndarray]] = {}
    for fe in db.scalars(select(FaceEmbedding).where(FaceEmbedding.model_name == engine.model_name)):
        known.setdefault(fe.student_id, []).append(np.frombuffer(fe.vector, np.float32))
    students = {st.id: st for st in db.scalars(select(Student))}
    by_number = {st.student_number: st for st in students.values()}
    by_name = {st.full_name.lower(): st for st in students.values()}
    gallery = Gallery(known) if known else None

    items, vectors, hashes = [], {}, {}
    for i, (name, raw) in enumerate(files):
        ext = Path(name).suffix.lower()
        item = {"index": i, "file": Path(name).name, "notes": []}
        items.append(item)
        if ext not in PHOTO_EXT:
            item.update(status="unsupported", notes=[f"not a photo type ({ext or 'no extension'})"])
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes:
            item.update(status="duplicate_file", notes=[f"identical to {items[hashes[digest]]['file']}"])
            continue
        hashes[digest] = i
        (d / f"{i:04d}{ext}").write_bytes(raw)
        item["stored"] = f"{i:04d}{ext}"
        img = _decode(raw)
        if img is None:
            item.update(status="unreadable", notes=["the file is not a readable image"])
            continue
        a = _analyse(engine, img)
        emb = a.pop("embedding")
        item.update(a)
        number, pname = parse_name(Path(name))
        item["proposed_name"], item["proposed_number"] = pname, number
        if emb is None:
            continue
        vectors[i] = emb
        # Same picture already enrolled?
        if gallery is not None:
            scores = gallery.per_student_scores(emb)
            sid, best = max(scores.items(), key=lambda kv: kv[1])
            st = students.get(sid)
            item["best_match"] = {"student_id": sid, "full_name": st.full_name if st else None,
                                  "student_number": st.student_number if st else None, "similarity": round(best, 3)}
            if best >= DUPLICATE_PHOTO_SIM:
                item["status"] = "already_enrolled"
                item["notes"].append(f"this photo is already enrolled for {st.full_name if st else sid}")
        # Proposal: number, then exact name, then a strong face match; else a new student.
        existing = by_number.get(number) if number else None
        existing = existing or by_name.get(pname.lower())
        bm = item.get("best_match")
        if existing is None and bm and bm["similarity"] >= s.accept_threshold:
            existing = students.get(bm["student_id"])
            item["notes"].append(f"file name says '{pname}', but the face matches {existing.full_name} "
                                 f"({bm['similarity']:.2f}) - check")
        elif existing is not None and bm and bm["student_id"] != existing.id and bm["similarity"] >= s.accept_threshold:
            item["notes"].append(f"name matches {existing.full_name}, but the face looks like {bm['full_name']} "
                                 f"({bm['similarity']:.2f}) - possible mix-up")
        elif bm and existing is None and bm["similarity"] >= s.review_threshold:
            item["notes"].append(f"looks a bit like {bm['full_name']} ({bm['similarity']:.2f}) - make sure they "
                                 "are different people")
        if existing is not None:
            item["proposal"] = {"action": "existing", "student_id": existing.id, "full_name": existing.full_name}
        else:
            item["proposal"] = {"action": "new", "full_name": pname, "student_number": number or portal_number(pname)}
        if item["status"] not in USABLE:
            item["proposal"] = {"action": "skip"}

    # Photos proposed for the same person should look alike.
    groups: dict[str, list[int]] = {}
    for it in items:
        p = it.get("proposal") or {}
        if p.get("action") in ("new", "existing") and it["index"] in vectors:
            key = f"id:{p['student_id']}" if p["action"] == "existing" else f"new:{p['full_name'].lower()}"
            groups.setdefault(key, []).append(it["index"])
    for idx in groups.values():
        ref = vectors[idx[0]]
        for j in idx[1:]:
            sim = float(ref @ vectors[j])
            if sim < SAME_PERSON_MIN:
                items[j]["notes"].append(f"does not look much like {items[idx[0]]['file']} (similarity {sim:.2f}) "
                                         "- same person?")

    counts: dict[str, int] = {}
    for it in items:
        counts[it.get("status", "?")] = counts.get(it.get("status", "?"), 0) + 1
    batch = {"batch_id": batch_id, "model_name": engine.model_name, "created": time.time(), "items": items,
             "counts": counts, "proposed_new_students": len({k for k in groups if k.startswith("new:")})}
    if vectors:
        np.savez(d / "embeddings.npz", **{str(k): v for k, v in vectors.items()})
    (d / "batch.json").write_text(json.dumps(batch, indent=1))
    audit(db, "import.stage", "import_batch", None, batch_id=batch_id, files=len(files), counts=counts)
    db.commit()
    return batch


def get_batch(batch_id: str) -> dict:
    return json.loads((_batch_dir(batch_id) / "batch.json").read_text())


def photo_path(batch_id: str, index: int) -> Path:
    b = get_batch(batch_id)
    if not 0 <= index < len(b["items"]) or not b["items"][index].get("stored"):
        raise ImportError_("no stored photo for this item")
    return _batch_dir(batch_id) / b["items"][index]["stored"]


def discard_batch(db: Session, batch_id: str) -> None:
    shutil.rmtree(_batch_dir(batch_id))
    audit(db, "import.discard", "import_batch", None, batch_id=batch_id)
    db.commit()


def confirm_batch(db: Session, batch_id: str, decisions: list[dict], course_id: int | None) -> dict:
    """Apply the administrator's per-photo decisions. All-or-nothing: any invalid decision
    aborts before anything is stored."""
    s = get_settings()
    d = _batch_dir(batch_id)
    batch = get_batch(batch_id)
    items = batch["items"]
    vecs = dict(np.load(d / "embeddings.npz")) if (d / "embeddings.npz").exists() else {}
    course = None
    if course_id is not None:
        course = db.get(Course, course_id)
        if course is None:
            raise ImportError_("course not found")

    plan, errors = [], []
    seen = set()
    for dec in decisions:
        i = dec["index"]
        if not 0 <= i < len(items) or i in seen:
            errors.append(f"item {i}: unknown or repeated")
            continue
        seen.add(i)
        it = items[i]
        if dec["action"] == "skip":
            continue
        if it.get("status") not in USABLE or str(i) not in vecs:
            errors.append(f"{it['file']}: cannot be enrolled ({it.get('status')})")
            continue
        if dec["action"] == "existing":
            st = db.get(Student, dec.get("student_id") or -1)
            if st is None:
                errors.append(f"{it['file']}: choose an existing student")
                continue
            plan.append((it, ("existing", st.id)))
        else:
            name = " ".join((dec.get("full_name") or it.get("proposed_name") or "").split())
            if not name:
                errors.append(f"{it['file']}: a new student needs a name")
                continue
            number = (dec.get("student_number") or it.get("proposed_number") or portal_number(name)).strip()
            plan.append((it, ("new", number, name)))
    # A new student number must not belong to someone else already.
    for it, target in plan:
        if target[0] == "new":
            other = db.scalar(select(Student).where(Student.student_number == target[1]))
            if other is not None and other.full_name.lower() != target[2].lower():
                errors.append(f"{it['file']}: student number {target[1]} already belongs to {other.full_name}")
    if errors:
        raise ImportError_("; ".join(errors))

    created, photos, skipped = {}, 0, []
    face_counts: dict[int, int] = {}
    for it, target in plan:
        if target[0] == "existing":
            sid = target[1]
        else:
            _, number, name = target
            st = db.scalar(select(Student).where(Student.student_number == number))
            if st is None:
                st = Student(student_number=number, full_name=name, institution="photo import")
                db.add(st)
                db.flush()
                created[st.id] = name
                audit(db, "student.create", "student", st.id, source="photo_import", batch_id=batch_id)
            sid = st.id
        if sid not in face_counts:
            face_counts[sid] = len(db.scalars(select(FaceEmbedding.id).where(FaceEmbedding.student_id == sid)).all())
        if face_counts[sid] >= s.max_faces_per_student:
            skipped.append(f"{it['file']}: student already has {s.max_faces_per_student} reference photos")
            continue
        emb = vecs[str(it["index"])].astype(np.float32)
        path = None
        if s.keep_enrollment_images:
            ed = s.private_dir / "enrollment" / str(sid)
            ed.mkdir(parents=True, exist_ok=True)
            path = ed / f"import_{batch_id[:8]}_{it['stored']}"
            shutil.copyfile(d / it["stored"], path)
        db.add(FaceEmbedding(student_id=sid, vector=emb.tobytes(), dim=int(emb.shape[0]), model_name=batch["model_name"],
                             det_score=float(it.get("det_score") or 0), image_path=str(path) if path else None,
                             origin="photo", face_px=it.get("face_px"),
                             quality_note="; ".join(it.get("notes") or []) or None))
        face_counts[sid] += 1
        photos += 1
        if course is not None and not db.scalar(
                select(Enrollment.id).where(Enrollment.course_id == course.id, Enrollment.student_id == sid)):
            db.add(Enrollment(course_id=course.id, student_id=sid))
            db.flush()
    audit(db, "import.confirm", "import_batch", None, batch_id=batch_id, created=len(created), photos=photos,
          course_id=course_id)
    db.commit()
    shutil.rmtree(d, ignore_errors=True)  # staged student photos are not kept after the decision
    return {"created_students": [{"id": k, "full_name": v} for k, v in created.items()], "photos_added": photos,
            "skipped": skipped}
