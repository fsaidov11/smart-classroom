"""Administration: students, face enrollment, courses, cameras, classrooms."""
import uuid
from pathlib import Path

import cv2
import httpx
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import require
from app.api.dahua import dss_http_error
from app.attendance import import_review
from app.attendance.service import audit
from app.config import Settings, get_settings
from app.dahua import DSSError
from app.db import get_db
from app.models import (
    AttendanceRecord,
    Camera,
    Classroom,
    Course,
    Enrollment,
    FaceEmbedding,
    RecognitionReview,
    Student,
)
from app.schemas import (
    CameraIn,
    CameraOut,
    CameraPatch,
    ClassroomIn,
    ClassroomOut,
    ClassroomPatch,
    CourseIn,
    CourseOut,
    CoursePatch,
    EnrollIn,
    FaceOut,
    ImportConfirmIn,
    StudentIn,
    StudentOut,
    StudentPatch,
)
from app.vision.engine import get_face_engine
from app.vision.matcher import Gallery
from app.vision.quality import check_quality
from app.vision.sources import mask_source, probe_source

router = APIRouter()

ENROLL_MIN_FACE_PX = 80  # reference photos must be clearly better than classroom crops
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _commit(db: Session, what: str) -> None:
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"{what} already exists")


def _get(db: Session, model, obj_id: int):
    obj = db.get(model, obj_id)
    if obj is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{model.__name__} {obj_id} not found")
    return obj


# ---------------------------------------------------------------- students
@router.post("/students", response_model=StudentOut, status_code=201)
def create_student(body: StudentIn, db: Session = Depends(get_db)):
    s = Student(**body.model_dump())
    db.add(s)
    _commit(db, "student number")
    audit(db, "student.create", "student", s.id)
    db.commit()
    return s


@router.get("/students", response_model=list[StudentOut])
def list_students(active: bool | None = None, q: str | None = None, db: Session = Depends(get_db)):
    stmt = select(Student).order_by(Student.full_name)
    if active is not None:
        stmt = stmt.where(Student.active.is_(active))
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(Student.full_name.ilike(like) | Student.student_number.ilike(like))
    return list(db.scalars(stmt))


def _apply(obj, patch) -> dict:
    changes = patch.model_dump(exclude_unset=True)
    for k, v in changes.items():
        setattr(obj, k, v)
    return changes


@router.get("/students/{student_id}")
def student_detail(student_id: int, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    """Profile plus enrollment-quality review: how many reference faces, from where, and whether
    they look like one person (a low minimum similarity usually means a wrong photo)."""
    st = _get(db, Student, student_id)
    faces = list(st.faces)
    vecs = [np.frombuffer(f.vector, np.float32) for f in faces if f.model_name == (faces[0].model_name if faces else "")]
    pair = [float(vecs[i] @ vecs[j]) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    warnings = []
    if not faces:
        warnings.append("no reference photo: this student cannot be recognised automatically")
    elif len(faces) == 1:
        warnings.append("only one reference photo: add 2-4 more (different days, lighting, with/without glasses)")
    if pair and min(pair) < 0.30:
        warnings.append(f"two reference photos look like different people (similarity {min(pair):.2f}): check them")
    courses = db.execute(select(Course.id, Course.code, Course.name).join(Enrollment, Enrollment.course_id == Course.id)
                         .where(Enrollment.student_id == student_id).order_by(Course.code)).all()
    n_att = db.scalar(select(func.count(AttendanceRecord.id)).where(AttendanceRecord.student_id == student_id))
    return {
        **StudentOut.model_validate(st).model_dump(),
        "faces": [{**FaceOut.model_validate(f).model_dump(), "has_image": bool(f.image_path and Path(f.image_path).exists())}
                  for f in faces],
        "face_consistency_min": round(min(pair), 3) if pair else None,
        "max_faces": settings.max_faces_per_student,
        "warnings": warnings,
        "courses": [{"id": c.id, "code": c.code, "name": c.name} for c in courses],
        "attendance_records": n_att,
    }


@router.patch("/students/{student_id}", response_model=StudentOut)
def update_student(student_id: int, body: StudentPatch, db: Session = Depends(get_db)):
    st = _get(db, Student, student_id)
    changes = _apply(st, body)
    _commit(db, "student number")
    audit(db, "student.update", "student", st.id, **changes)
    db.commit()
    return st


@router.delete("/students/{student_id}", status_code=204)
def delete_student(student_id: int, confirm: str = Query(..., description="the student's number, to confirm"),
                   db: Session = Depends(get_db)):
    """Deletion policy: a student WITH attendance history cannot be deleted (that would rewrite
    past attendance lists); deactivate them and erase their faces instead. A student without
    history is deleted together with their reference photos, embeddings and enrollments."""
    st = _get(db, Student, student_id)
    if confirm != st.student_number:
        raise HTTPException(422, "confirm must equal the student's number")
    n_att = db.scalar(select(func.count(AttendanceRecord.id)).where(AttendanceRecord.student_id == student_id))
    if n_att:
        raise HTTPException(409, f"student has {n_att} attendance record(s); deactivate the student "
                                 "(PATCH active=false) and erase their faces instead of deleting")
    for f in list(st.faces):
        _unlink(f.image_path)
    for rv in db.scalars(select(RecognitionReview).where(RecognitionReview.candidate_student_id == student_id)):
        _unlink(rv.crop_path)
        db.delete(rv)
    for e in db.scalars(select(Enrollment).where(Enrollment.student_id == student_id)):
        db.delete(e)
    db.delete(st)
    audit(db, "student.delete", "student", student_id, student_number=st.student_number)
    db.commit()


def _unlink(path: str | None) -> None:
    if path:
        Path(path).unlink(missing_ok=True)


@router.get("/students/{student_id}/faces", response_model=list[FaceOut])
def list_faces(student_id: int, db: Session = Depends(get_db)):
    _get(db, Student, student_id)
    return list(db.scalars(select(FaceEmbedding).where(FaceEmbedding.student_id == student_id)))


@router.post("/students/{student_id}/faces", response_model=FaceOut, status_code=201)
def enroll_face(
    student_id: int,
    image: UploadFile = File(...),
    force: bool = Query(False, description="skip the identity-consistency checks"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    """Register one reference photo. Exactly one clear face must be visible."""
    student = _get(db, Student, student_id)
    if len(student.faces) >= settings.max_faces_per_student:
        raise HTTPException(409, f"student already has {settings.max_faces_per_student} reference faces")

    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image larger than 10 MB")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "file is not a readable image")

    engine = get_face_engine()
    frame, faces = detect_upright(engine, frame)
    if len(faces) != 1:
        raise HTTPException(422, f"expected exactly one face, found {len(faces)}")
    face = faces[0]
    q = check_quality(frame, face, min_face_px=ENROLL_MIN_FACE_PX,
                      min_det_score=max(settings.min_det_score, 0.7), min_blur_var=settings.min_blur_var * 1.5)
    if not q.ok:
        raise HTTPException(422, f"photo rejected: {q.reason} (face {q.face_px}px, sharpness {q.blur_var:.0f})")

    if not force:
        _check_identity_consistency(db, student_id, face.embedding, engine.model_name, settings)

    image_path = None
    if settings.keep_enrollment_images:
        d = settings.private_dir / "enrollment" / str(student_id)
        d.mkdir(parents=True, exist_ok=True)
        image_path = str(d / f"{uuid.uuid4().hex}.jpg")
        cv2.imwrite(image_path, frame)

    fe = FaceEmbedding(
        student_id=student_id,
        vector=face.embedding.astype(np.float32).tobytes(),
        dim=int(face.embedding.shape[0]),
        model_name=engine.model_name,
        det_score=face.det_score,
        image_path=image_path,
    )
    db.add(fe)
    audit(db, "face.enroll", "student", student_id, forced=force)
    db.commit()
    return fe


def detect_upright(engine, frame):
    """Detect faces; if none, retry rotated (phone photos are often saved sideways).
    Returns the (possibly rotated) image and its faces."""
    faces = engine.detect(frame)
    if faces:
        return frame, faces
    for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
        rotated = cv2.rotate(frame, turn)
        faces = engine.detect(rotated)
        if faces:
            return rotated, faces
    return frame, []


def _check_identity_consistency(db: Session, student_id: int, emb: np.ndarray, model: str, s: Settings) -> None:
    rows = db.execute(
        select(FaceEmbedding.student_id, FaceEmbedding.vector).where(FaceEmbedding.model_name == model)
    ).all()
    own = [np.frombuffer(v, np.float32) for sid, v in rows if sid == student_id]
    others: dict[int, list[np.ndarray]] = {}
    for sid, v in rows:
        if sid != student_id:
            others.setdefault(sid, []).append(np.frombuffer(v, np.float32))

    if others:
        scores = Gallery(others).per_student_scores(emb)
        sid, best = max(scores.items(), key=lambda kv: kv[1])
        if best >= s.accept_threshold:
            raise HTTPException(409, f"this face strongly matches another registered student (id {sid}, "
                                     f"similarity {best:.2f}); check for a mix-up or use force=true")
    if own and max(float(o @ emb) for o in own) < s.review_threshold:
        raise HTTPException(409, "this photo does not look like the student's existing reference photos "
                                 "(use force=true only after checking it manually)")


@router.delete("/students/{student_id}/faces/{face_id}", status_code=204)
def delete_face(student_id: int, face_id: int, db: Session = Depends(get_db)):
    f = _get(db, FaceEmbedding, face_id)
    if f.student_id != student_id:
        raise HTTPException(404, "face not found for this student")
    _unlink(f.image_path)
    db.delete(f)
    audit(db, "face.delete", "student", student_id, face_id=face_id)
    db.commit()


@router.get("/students/{student_id}/faces/{face_id}/image", dependencies=[Depends(require())])
def face_image(student_id: int, face_id: int, db: Session = Depends(get_db)):
    """Reference photo (administrators only: student photographs are personal data)."""
    f = _get(db, FaceEmbedding, face_id)
    if f.student_id != student_id or not f.image_path or not Path(f.image_path).exists():
        raise HTTPException(404, "no stored image for this face")
    return FileResponse(f.image_path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/students/{student_id}/faces", status_code=204)
def erase_faces(student_id: int, db: Session = Depends(get_db)):
    """Right-to-erasure: remove all biometric data for a student."""
    from pathlib import Path

    student = _get(db, Student, student_id)
    for f in list(student.faces):
        if f.image_path:
            Path(f.image_path).unlink(missing_ok=True)
        db.delete(f)
    audit(db, "face.erase_all", "student", student_id)
    db.commit()


# ---------------------------------------------------------------- courses
@router.post("/courses", response_model=CourseOut, status_code=201)
def create_course(body: CourseIn, db: Session = Depends(get_db)):
    if body.classroom_id is not None:
        _get(db, Classroom, body.classroom_id)
    c = Course(**body.model_dump())
    db.add(c)
    _commit(db, "course code")
    return c


@router.get("/courses", response_model=list[CourseOut])
def list_courses(db: Session = Depends(get_db)):
    return list(db.scalars(select(Course).order_by(Course.code)))


@router.patch("/courses/{course_id}", response_model=CourseOut)
def update_course(course_id: int, body: CoursePatch, db: Session = Depends(get_db)):
    c = _get(db, Course, course_id)
    if body.classroom_id is not None:
        _get(db, Classroom, body.classroom_id)
    changes = _apply(c, body)
    _commit(db, "course code")
    audit(db, "course.update", "course", c.id, **changes)
    db.commit()
    return c


@router.delete("/courses/{course_id}/enrollments/{student_id}", status_code=204)
def unenroll(course_id: int, student_id: int, db: Session = Depends(get_db)):
    """Remove a student from a course. Past attendance records of the course are kept."""
    e = db.scalar(select(Enrollment).where(Enrollment.course_id == course_id, Enrollment.student_id == student_id))
    if e is None:
        raise HTTPException(404, "student is not enrolled in this course")
    db.delete(e)
    audit(db, "enrollment.delete", "course", course_id, student_id=student_id)
    db.commit()


@router.post("/courses/{course_id}/enrollments")
def enroll_students(course_id: int, body: EnrollIn, db: Session = Depends(get_db)):
    _get(db, Course, course_id)
    existing = set(db.scalars(select(Enrollment.student_id).where(Enrollment.course_id == course_id)))
    added = 0
    for sid in set(body.student_ids):
        _get(db, Student, sid)
        if sid not in existing:
            db.add(Enrollment(course_id=course_id, student_id=sid))
            added += 1
    db.commit()
    return {"added": added}


@router.get("/courses/{course_id}/students", response_model=list[StudentOut])
def course_students(course_id: int, db: Session = Depends(get_db)):
    from app.attendance.service import enrolled_students

    _get(db, Course, course_id)
    return enrolled_students(db, course_id)


# ---------------------------------------------------------------- cameras
def _camera_out(c: Camera) -> CameraOut:
    return CameraOut(id=c.id, name=c.name, source_masked=mask_source(c.source), active=c.active)


@router.post("/cameras", response_model=CameraOut, status_code=201)
def create_camera(body: CameraIn, db: Session = Depends(get_db)):
    c = Camera(**body.model_dump())
    db.add(c)
    _commit(db, "camera name")
    return _camera_out(c)


@router.get("/cameras", response_model=list[CameraOut], dependencies=[Depends(require())])
def list_cameras(db: Session = Depends(get_db)):
    return [_camera_out(c) for c in db.scalars(select(Camera).order_by(Camera.name))]


@router.patch("/cameras/{camera_id}", response_model=CameraOut)
def update_camera(camera_id: int, body: CameraPatch, db: Session = Depends(get_db)):
    c = _get(db, Camera, camera_id)
    changes = _apply(c, body)
    _commit(db, "camera name")
    audit(db, "camera.update", "camera", c.id, fields=sorted(changes))  # never log the URL (credentials)
    db.commit()
    return _camera_out(c)


@router.get("/cameras/{camera_id}/health", dependencies=[Depends(require())])
def camera_health(camera_id: int, db: Session = Depends(get_db)):
    """Opens the camera and waits for one frame."""
    cam = _get(db, Camera, camera_id)
    try:
        return {"camera_id": cam.id, **probe_source(cam.source)}
    except (DSSError, httpx.HTTPError) as e:
        raise dss_http_error(e, 'registered camera test') from None


# ---------------------------------------------------------------- classrooms
@router.post("/classrooms", response_model=ClassroomOut, status_code=201)
def create_classroom(body: ClassroomIn, db: Session = Depends(get_db)):
    if body.camera_id is not None:
        _get(db, Camera, body.camera_id)
    c = Classroom(**body.model_dump())
    db.add(c)
    _commit(db, "classroom name")
    return c


@router.get("/classrooms", response_model=list[ClassroomOut])
def list_classrooms(db: Session = Depends(get_db)):
    return list(db.scalars(select(Classroom).order_by(Classroom.name)))


@router.patch("/classrooms/{classroom_id}", response_model=ClassroomOut)
def update_classroom(classroom_id: int, body: ClassroomPatch, db: Session = Depends(get_db)):
    c = _get(db, Classroom, classroom_id)
    if body.camera_id is not None:
        _get(db, Camera, body.camera_id)
    changes = _apply(c, body)
    _commit(db, "classroom name")
    audit(db, "classroom.update", "classroom", c.id, **changes)
    db.commit()
    return c


# ---------------------------------------------------------------- photo import with review
MAX_BATCH_FILES = 500


@router.post("/imports", status_code=201)
def stage_import(files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    """Upload a set of photos (e.g. everything in the portal Photos folder). Nothing is enrolled:
    the answer lists, per photo, what was found and what is proposed, for an administrator to
    confirm with POST /imports/{batch_id}/confirm."""
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(413, f"at most {MAX_BATCH_FILES} photos per batch")
    data = []
    for f in files:
        raw = f.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{f.filename}: image larger than 10 MB")
        data.append((f.filename or "photo.jpg", raw))
    return import_review.stage_batch(db, data, get_face_engine())


@router.get("/imports/{batch_id}", dependencies=[Depends(require())])
def get_import(batch_id: str):
    try:
        return import_review.get_batch(batch_id)
    except import_review.ImportError_ as e:
        raise HTTPException(404, str(e))


@router.get("/imports/{batch_id}/photos/{index}", dependencies=[Depends(require())])
def import_photo(batch_id: str, index: int):
    try:
        p = import_review.photo_path(batch_id, index)
    except import_review.ImportError_ as e:
        raise HTTPException(404, str(e))
    return FileResponse(p, headers={"Cache-Control": "no-store"})


@router.post("/imports/{batch_id}/confirm")
def confirm_import(batch_id: str, body: ImportConfirmIn, db: Session = Depends(get_db)):
    try:
        return import_review.confirm_batch(db, batch_id, [d.model_dump() for d in body.decisions], body.course_id)
    except import_review.ImportError_ as e:
        db.rollback()
        raise HTTPException(404 if "not found" in str(e) else 422, str(e))


@router.delete("/imports/{batch_id}", status_code=204)
def discard_import(batch_id: str, db: Session = Depends(get_db)):
    try:
        import_review.discard_batch(db, batch_id)
    except import_review.ImportError_ as e:
        raise HTTPException(404, str(e))
