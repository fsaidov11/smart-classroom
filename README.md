# Smart Classroom

One platform, three AI agents on the classroom camera:

| Agent | What it does | Who uses it |
|---|---|---|
| **1. Attendance** | Recognises enrolled students and marks them present; uncertain faces go to the teacher | Teacher |
| **2. General class (lesson)** | **Behaviour rating per student** (facing the front, phone, head on the desk, talking, turned away, raised hands) plus a class-level summary every 5 minutes | Teacher |
| **3. Exam proctoring** | Live events per student with clip evidence: phone (in the hands, on the desk), photographing the paper or screen, head far down and still, hands hidden, talking, standing up, unnatural position, head turns and stares, strangers | Exam mentor |

The AI never decides alone: uncertain attendance goes to the teacher, every exam alert is
reviewed by a person, and nothing claims to measure attention or cheating.

All three work on a live IP camera **or a recorded lesson** (MP4, MOV, Dahua `.dav` …). Students,
courses and classrooms are managed in the platform itself; no university system is needed.

Documents: `docs/architecture.md`, `docs/technical_specification.md`, `docs/v0.3_audit.md` (what
changed in v0.3 and why),
`docs/model_benchmark.md`.

## Exam vs general class: judged differently

| | Exam | General class |
|---|---|---|
| Question | Did anyone break the rules? | How did each student take part? |
| Output | Events with clips, a suspicion ranking, mentor review | A behaviour rating 0-100 per student |
| Standing | Raised ("nobody stands in an exam") | Normal (answering at the board) |
| Talking | Raised (serious) | Counts a little |
| Phone | Raised (serious; red flag when photographing) | Lowers the rating most |
| Head down | Raised when far down and still 10 s | Writing is normal; head on the desk lowers the rating |

Rules per exam type (paper / computer lab) are edited on the Criteria page. Code: `app/proctor/`
(exam) and `app/agents/activity/ratings.py` (lessons).

## Quick start (macOS, Apple silicon)

```bash
git clone https://github.com/fsaidov11/smart-classroom.git && cd smart-classroom
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-ai.txt
cp .env.example .env        # fill in SC_DSS_* (camera server login) and keys; ask the project owner
mkdir -p data models
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000     # open http://127.0.0.1:8000/
python -m pytest -q          # 136 tests
```
The detector, face and pose models download on first use into `./models`. The optional OWLv2 "second
look" (~620 MB) is not downloaded automatically: see `docs/DEPLOY.md`. Student data, photos, the
database and camera recordings are never in this repository.

## New in v0.3

- **Attendance that works from a ceiling camera**: faces are tracked across frames and decided on
  the averaged embedding (≥ 3 frames, score + margin), instead of frame by frame.
- **Recorded lessons**: upload a recording to a session; the 10-minute window is measured in video
  time and recognition times use the recorder's clock. `scripts/inspect_video.py` checks a file and
  reads the clock from Dahua `.dav` files.
- **Administration in the dashboard**: students (edit, deactivate, delete policy, photo quality
  review), photo import with a per-photo review step, courses (term, room, enroll / remove),
  classrooms without cameras, cameras.
- **Exports**: CSV and PDF with status, first recognized at, video time, similarity, verification.
- **Activity**: tiled person detection for 4 MP cameras, ByteTrack-style tracking, MoveNet pose
  (raised hands, experimental standing), episodes with durations, annotated video, every number
  labelled observed / estimated / experimental.
- **Optional university API**: a data-provider interface with a manual provider and a placeholder
  for the university system; existing v0.2 databases are upgraded in place.

## What changed from the original attendance project

| | Original capstone app | This platform |
|---|---|---|
| Face model | dlib HOG + 128-d ResNet | **InsightFace buffalo_l** (SCRFD + ArcFace 512-d), detector size adapted to camera frames |
| At 36 px faces (benchmark) | 30/69 correct | **66/69 correct**, 0 wrong in both |
| Install on Windows | dlib-bin workaround, setuptools pin | plain `pip install` |
| Agents | attendance | attendance + classroom activity + exam invigilation |
| Access | none | administrator / teacher / supervisor keys |
| Kept from the original | portal-photo import (file naming, rotation retry, same-person checks, linking), 2-sighting rule, roster per course, 10-minute window, teacher overrides with audit, CSV, IP cameras over RTSP/TCP, group-photo attendance, live camera view |

Your old database holds dlib encodings, which cannot be converted to ArcFace. Re-import the
portal photos (one command, below).

## Status: what is tested

| | |
|---|---|
| Tested, automated (62 tests, ~15 s) | every attendance, activity and exam rule; track-mode recognition; video-time window; data management and deletion policy; photo import review; provider sync; ByteTrack; episodes; standing geometry; database upgrade; exports; roles |
| Run with real models on real recordings | attendance on both uploaded lectures; activity on both; exam monitoring on the uploaded clip; portal import of the `Photos` folder (21 students, 23 photos, 0 problems) — see `docs/video_experiments.md` |
| **Not yet measured** | whether each automatic recognition is the right person (nobody has labelled the recordings yet: use the verification sheets); raised-hand, standing and movement accuracy |

## Setup

Python **3.10 or newer** (tested on 3.13).

**Windows (PowerShell)**
```powershell
cd smart_classroom
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-ai.txt
python -m pytest                 # 62 tests
copy .env.example .env           # then put real keys in it
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Ubuntu**
```bash
cd smart_classroom
python3 -m venv .venv && source .venv/bin/activate     # sudo apt install python3-venv if needed
pip install -r requirements.txt -r requirements-ai.txt
python -m pytest
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

First start downloads buffalo_l (~280 MB, to `~/.insightface`) when a face is first processed,
and YOLOX-s (~36 MB) and MoveNet (~25 MB) into `./models` when activity or exam monitoring first
starts. Optional: FFmpeg on PATH (`winget install Gyan.FFmpeg`) for browser-playable annotated videos
and `scripts/inspect_video.py`.

Open **http://localhost:8000** (dashboard; enter a key) and **http://localhost:8000/docs** (API).

## First run with your class

1. Dashboard with the administrator key → **Administration**:
   - **Import photos**: choose all portal photos, check each proposal (new student / existing /
     skip), pick the course, confirm. (Command-line alternative:
     `python -m app.attendance.portal_import Photos --course CS301 --course-name "Computer Vision"`.)
   - **Courses**: add term and room; **Classrooms & cameras**: add the room and its camera, **Test** it.
   - **Students**: open a student to see their reference photos and warnings; add 2–4 more photos for
     anyone with only one.
2. Dashboard with the teacher key: **New session** (live camera or *Upload a recording*) → **Take
   attendance**. Check "Needs your check", correct anything wrong, **Finalize**, download CSV/PDF.
   Switch to **Classroom activity** → tick *Save annotated video* → **Start analysis**.
3. Dashboard with the supervisor key: **New exam session** → **Start monitoring**.

### Analyse a recording from the command line

```bash
python scripts/inspect_video.py lecture.dav            # codec, fps, decode errors, recorder clock
python scripts/run_video_experiment.py --video lecture.dav --photos Photos --out results/lecture \
    --agents attendance,activity --recording-start "2026-10-13 09:25:01+05:00"
python scripts/verification_sheet.py --db results/lecture/experiment.db --video lecture.dav --out check.jpg
```

The last one puts each automatically recognised student's enrollment photo next to the camera face,
for a person who knows the class to confirm or reject.

## Connect an IP camera and check each agent

### 1. Find and test the camera address

| Camera | Address to try (main stream) |
|---|---|
| Hikvision | `rtsp://admin:PASSWORD@IP:554/Streaming/Channels/101` |
| Dahua / Imou | `rtsp://admin:PASSWORD@IP:554/cam/realmonitor?channel=1&subtype=0` |
| TP-Link Tapo / VIGI | `rtsp://USER:PASSWORD@IP:554/stream1` (camera account set in the Tapo app) |
| Reolink | `rtsp://admin:PASSWORD@IP:554/h264Preview_01_main` |
| Phone ("IP Webcam" app, Android) | `http://PHONE_IP:8080/video` |
| Laptop webcam | `0` |

The PC and the camera must be on the same network. Then:

```bash
python scripts/check_camera.py "rtsp://admin:PASSWORD@192.168.1.64:554/Streaming/Channels/101"
```

It connects, prints the resolution, counts faces and people, says whether faces are big enough,
and saves `camera_check.jpg` with boxes. Fix the address or camera position until faces are green.

### 2. Register it (server running, administrator key)

```bash
python -m app.attendance.portal_import Photos --course CS301 --course-name "Computer Vision"
python scripts/quick_setup.py --key YOUR_ADMIN_KEY --room "Room 204" --camera "rtsp://..." --course CS301 --session "Test"
```

### 3. Check attendance (teacher key)

Put your own portal photo in `Photos` (already there for the class). Dashboard → Attendance →
choose CS301 and the session → **Take attendance** (window 2 min is enough) → sit in front of the
camera. Your box turns green with your name in the camera view, and after 3 frames you are
**Present**. Turn half away: you should land in "Needs your check" or stay "Not recognized",
never be confused with someone else.

### 4. Check classroom activity (teacher key)

Classroom activity → Summary every **1 min** → **Start analysis**. For one minute look at the
camera; next minute look down at the desk; next minute hold a phone in view. After each minute a
point appears on the chart: facing the front high, then looking down high, then a phone counted.

### 5. Check exam monitoring (supervisor key)

Choose **Extra detail for small phones** when creating an exam if phones occupy few pixels in the image. It uses tiled detection and requires the detector to rank the phone class first. The extra cropped passes can slow processing. Phone alerts follow the object across nearby person-track changes and still require repeated observations for supervisor review.

Exam monitoring → **New exam session**: room = your camera, expected people = 1 → **Start
monitoring**. Hold a phone visible for about 5 seconds → a "Phone visible" alert with a snapshot.
Ask a second person to stand in view for 5+ seconds → "More people than expected". Review each
alert with one of the four buttons; download the report.

### No camera yet?

Register a video file as the camera (`--camera C:\videos\classroom.mp4`). A free 1080p classroom
clip: `classroom.mp4` from github.com/intel-iot-devkit/sample-videos (CC BY 4.0). All three agents
work on it exactly as on a live camera, just faster than real time.

## Settings that matter most

| Setting | Default | Change when |
|---|---|---|
| `SC_RECOGNITION_MODE` | track | `frame` = v0.2 per-frame rule |
| `SC_TRACK_ACCEPT_THRESHOLD` / `SC_TRACK_ACCEPT_MARGIN` | 0.40 / 0.20 | after labelling a recording of your camera |
| `SC_ACCEPT_THRESHOLD` / `SC_REVIEW_THRESHOLD` | 0.45 / 0.30 | frame mode and photos; after `scripts/calibrate.py` |
| `SC_CAMERA_DET_SIZE` | 1280 | 1920 for a 4K camera or a big room (slower) |
| `SC_MIN_FACE_PX` | 36 | the dashboard says many faces are "too small" (move/zoom the camera first) |
| `SC_YOLOX_MODEL` | yolox_s | `yolox_m` with a GPU |
| `SC_DETECTOR_TILES` | auto | `true` for a large hall at 1080p; `false` to save CPU |
| `SC_POSE_BACKEND` | movenet | `none` to save CPU (raised hands then "not measured") |

## Camera placement decides accuracy

Front of the room, facing the students, about 2–2.5 m high, 1080p or better, main stream (not
the low-resolution sub-stream), no window behind the students. Faces should be 40+ px wide.
"Facing the front" in the activity agent assumes this placement.

## Before real use

- **Approval and consent.** Biometric attendance and camera analysis need your university's
  approval, information to students, and a non-biometric alternative (manual marking works).
  `DELETE /api/students/{id}/faces` erases a student's biometric data.
- **Model licences.** InsightFace code is MIT, but the buffalo_l weights are for
  non-commercial research. Fine for a university project; a commercial or production deployment
  needs a licence or another model. YOLOX, MoveNet and RTMPose are Apache-2.0.
- **Retention.** Exam evidence images are deleted after the exam's retention period (default
  30 days); review crops are deleted when attendance is finalised; staged import photos are deleted
  when the import is confirmed or discarded (or after 24 h). Annotated videos and verification
  sheets show students' faces: keep them in the private data folder.

## Layout

```
app/
  main.py              startup, routers, roles
  config.py            all SC_* settings
  models.py            database tables (attendance, activity, exam, events, audit)
  migrate.py           adds new columns to an existing database at start-up
  api/                 admin, attendance, activity, exam, system (live view, events)
  attendance/          rules, track/frame processor, runner, portal_import, import_review, export
  providers/           manual and university data providers, sync
  agents/base.py       shared frame loop, event log
  agents/activity/     indicators, time windows, reports
  agents/exam/         rules, alerts, evidence, review
  vision/              face engine, YOLOX (+tiling), MoveNet pose, ByteTrack tracker, observer, annotated video, camera hub
  static/index.html    dashboard
scripts/               check_camera.py, quick_setup.py, calibrate.py, benchmark_face_models.py,
                       inspect_video.py, run_video_experiment.py, verification_sheet.py
tests/                 62 tests
docs/                  architecture, technical specification, v0.3 audit, video experiments, model evaluation
```
