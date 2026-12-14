# Smart Classroom — System Architecture

Version 0.3 · 10 November 2026 (changes from v0.2: `docs/v0.3_audit.md`)

## Overview

Smart Classroom is one modular Python application that runs three independent AI agents on shared classroom cameras: attendance, classroom activity analysis and exam invigilation. It is a modular monolith: one process, one database, one API, with each agent isolated in its own module and its own worker threads. That keeps it simple to install on one university PC, while the boundaries are already where services would be split later.

| Agent | Input | Output | Human decision point |
| --- | --- | --- | --- |
| 1. Attendance | camera frames, enrolled face embeddings of the course | attendance record per student per session | teacher confirms uncertain matches and finalises the list |
| 2. Classroom activity | camera frames (no identification) | class-level indicators per time window | teacher interprets; nothing is graded or labelled |
| 3. Exam invigilation | camera frames (no identification), exam rules | alerts with evidence snapshots | supervisor reviews every alert |

The architecture optimises for five things, in this order:

1. **Human oversight.** No agent makes a final decision about a student.
2. **Failure isolation.** A crashed agent, a lost camera or a slow model stops only that run.
3. **Privacy by default.** Only attendance identifies people. Activity and exam agents compute no face embeddings, and their tracks are anonymous and reset per run.
4. **Swappable models.** Every model sits behind a small interface, so a better or licensed model replaces one file.
5. **Runs on what a university already has.** One CPU PC handles one classroom; a GPU server handles several.

## System context

![system context](img/system_context.png)

No user or outside system talks to a camera or the database directly: every request goes through the server, which checks the caller's role first. Cameras only send frames in; recorded lessons (MP4, MOV, Dahua `.dav` …) can be analysed instead of a live camera. The portal reads the event feed. Students and courses are managed in the platform itself; a university API can feed the same tables later through a data provider (see *Data sources*).

## Components

![component view](img/components.png)

Dependencies only point down: the API calls agents, agents call the vision layer and storage, and nothing in the vision layer knows which agent uses it. In code these are the folders `app/api`, `app/attendance` and `app/agents`, `app/vision`, and `app/models.py` + `data/private`.

## Shared vision pipeline

![vision pipeline](img/vision_pipeline.png)

One camera hub shares a live connection between the agents and the administrator's classroom preview. Each consumer holds a handle and the hub releases the capture after the last handle closes. Agent views show the newest frame with the boxes that the viewer's role may see.

## Agent 1: Attendance

Attendance turns a configurable recognition window (default 10 minutes) into one reviewable list per class session. Faces are only compared with students enrolled in that session's course, which keeps both errors and computing cost low.

Pipeline per sampled frame (1 per second): **detect → quality → align → embed → track → match → temporal verification → record**.

1. Detect every face (SCRFD, at 1280 px for camera frames) and align it on its five landmarks (done by InsightFace before embedding).
2. Quality gate: reject faces under 36 px, with detection score under 0.60 or too blurry (variance of Laplacian under 30).
3. Compute a 512-number ArcFace embedding.
4. **Track** each face across frames (IoU tracker on face boxes). A track's embedding is the mean of its frames' L2-normalised embeddings, so one bad frame (blur, side view) cannot decide alone.
5. After **3 observations** the track is matched against the course gallery only: **accept** when similarity ≥ 0.40 *and* at least 0.20 above the next student; **review** when ≥ 0.28 with a 0.10 margin, or when the same student is already visible in another live track; otherwise **unknown** (nobody is marked). Thresholds were set on the uploaded DII recordings from the distribution of wrong-student scores (highest observed: 0.216).
6. Accepted → present with the time of recognition (recording clock + video offset for recordings). The database enforces one record per student per session, and an automatic mark never overwrites a teacher's decision.
7. Each review keeps the track's best face crop and mean embedding. A teacher may confirm it and keep that camera face as an extra reference for the student (`camera_confirmed`), which teaches the gallery how the student looks from that camera.

The v0.2 per-frame rule (0.45 / 0.05, 2 sightings) remains available as `SC_RECOGNITION_MODE=frame` and is used for single photos. For recordings the window is measured in **video time**, so a 10-minute window covers the first 10 minutes of the recording however long processing takes.

After the window, the teacher confirms or rejects reviews, corrects any student, and finalises. Finalising is refused while reviews are open. Only then may unrecognised students be marked absent, and review crops are deleted.

Two other entry points use the same decision rule: a group photo or camera snapshot (one high-resolution image, so one sighting suffices), and bulk enrollment from portal photos (`portal_import`), which links a face to an existing student instead of creating a duplicate.

## Agent 2: Classroom activity

The activity agent reports what is visible across the whole class in fixed time periods (1, 5 or 10 minutes). It never identifies a student and never produces a per-student score.

Per sample (1 every 2 seconds), from the shared observer: people and phones (YOLOX; frames 2000+ px wide are split into overlapping tiles so seated students at the back are found), faces and head direction (no embeddings), body keypoints (MoveNet Thunder). People are followed with a ByteTrack-style tracker that keeps a number through partial occlusion and gives none to one-frame false detections. From these, for each anonymous person:

| Indicator | Rule | When it cannot be measured |
| --- | --- | --- |
| Facing the front | face visible, head turned less than 30° from the camera, not looking down | face hidden → counted as "face not visible", never as "not facing" |
| Looking down | head pitch more than 25° below the room's typical pitch | same |
| Phone visible | phone inside or next to the person for 2+ consecutive samples | — |
| Raised hand | wrist clearly above the head line, elbow above the shoulder (MoveNet keypoints) | pose off → "not measured", never 0 |
| Standing (experimental) | thigh hangs below the hip by ≥ 0.7 torso lengths | hips or knees hidden by desks → not counted |
| Moving (experimental) | a person's foot point travels ≥ 0.6 box heights in a period | — |
| Entering / leaving (experimental) | a confirmed track appears / disappears at the image edge or in a drawn door zone (after a 20 s warm-up) | — |

The room's typical pitch is learned during the run (median of all faces), because a camera mounted above head height sees everyone at about −15°. A fixed threshold would call the whole room "looking down".

Each period stores: median number of people, share of faces visible, share of visible faces facing the front and looking down, number of people with a visible phone, number of raised hands, and a visibility flag. Periods where fewer than half of the faces are visible are marked low-visibility and left out of the lesson summary. Every report carries the limitation statements shown on the dashboard and labels every number as *observed*, *estimated*, *experimental* or *unsupported* (attention, engagement and learning are never inferred). Runs also store **episodes** (phone visible, hand raised, standing) with start, end and duration per anonymous track, and can write an **annotated video** (boxes, track numbers, labels, video time and recording clock).

## Agent 3: Exam invigilation

The exam agent turns persistent visual events into alerts that a named supervisor reviews. It samples once per second, and every rule needs the event to last several samples, so a single wrong frame never raises an alert.

Each live exam counts a captured frame at most once and timestamps observations at capture. A camera reconnect or a break in decoded frames restarts the evidence window for the alert rules.

| Rule | Default | Fires when | Why it is on or off by default |
| --- | --- | --- | --- |
| Phone visible | on | phone in 3 of the last 5 samples, near a person or on its own | a phone in an exam room is almost always relevant |
| More people than expected | on (needs the expected count) | count above expected + tolerance for 5 samples | extra people are easy to verify |
| Restricted area | on (needs zones) | a person's feet inside a drawn zone for 3 samples | zones are drawn on purpose |
| Repeated head turns | **off** | 4 turns past 45° within 60 s by one person | usually innocent; the institution must opt in |
| Neighbours facing each other | **off** | two close faces turned toward each other for 5 samples | usually innocent; the institution must opt in |

Each alert repeats at most once per 60 seconds for the same person or place. An alert stores its type, time, confidence, a neutral description ("A mobile phone was visible near person #3 …"), and an evidence snapshot with the boxes drawn, if the exam keeps evidence.

The supervisor chooses one of four outcomes: the event happened, the camera was wrong, not relevant, or escalate to the institution's procedure. The model never uses the words cheating or misconduct, and "event happened" is explicitly not a finding that a rule was broken. Every decision records the reviewer's name, and every evidence view is logged.

## Data sources

Students, courses and enrollments are managed in the platform (administration screens, the reviewed photo import, or the command-line portal import). The university API is optional, not a prerequisite:

- `ManualDataProvider` exposes the platform's own records.
- `UniversityAPIProvider` is a placeholder that refuses to run until the real API (address, authentication, fields) is known; no endpoints are invented.
- `sync(db, provider)` writes provider records into the same tables, matched by `(data_source, external_id)` and then by student number or course code. It is idempotent, never deletes attendance, faces or exam data, and reports (does not delete) enrollments that disappeared upstream.

Photo import is a two-step process: photos are staged and checked, the administrator decides per photo (new student, existing student, skip), and only then are embeddings stored; staged photos are deleted afterwards. File names only propose a student.

## Data architecture

All application records live in one relational database (SQLite on a single PC, PostgreSQL on a server, same code through SQLAlchemy). Images live in a private folder outside the database. The tables fall into five groups:

| Group | Tables | Holds personal data? |
| --- | --- | --- |
| Institution | students, courses, enrollments, classrooms, cameras | names, student numbers; camera passwords (never returned by the API) |
| Biometrics | face\_embeddings | yes: 512-number face embeddings + path of the reference photo |
| Agent 1 | class\_sessions, attendance\_records, recognition\_reviews | attendance, review face crops |
| Agent 2 | activity\_runs, activity\_windows | **no**: class-level numbers only |
| Agent 3 | exam\_sessions, exam\_alerts | evidence image paths, reviewer names |
| Cross-cutting | agent\_events, audit\_log | event payloads, who did what |

**Biometric separation.** Embeddings are in their own table, tagged with the model that made them. Embeddings from different models are never compared, and one call erases all of a student's biometric data. In production this table can move to a separately protected schema.

**Events.** Every agent writes what it produced to `agent_events` with a unique idempotency key, for example `attendance:present:session=4:student=12`. A retried write can never create a duplicate. Other systems, such as the university portal, read new events by polling `GET /api/events?after_id=…`. A message broker can replace polling later without changing the agents.

**Upgrades.** At start-up `app/migrate.py` adds columns that newer code expects to an existing database (v0.3 only adds columns), so a v0.2 database keeps its data. Alembic replaces this when a change needs more than added columns.

**Retention.** Review crops are deleted when attendance is finalised. Exam evidence is deleted after each exam's retention period (default 30 days), checked at every server start and on demand. Reference photos are kept, because a model upgrade needs them to recompute embeddings.

## Security, privacy and reliability

**Access by role.** Every request carries an access key that maps to one role. Keys are compared in constant time.

| Role | Can | Cannot |
| --- | --- | --- |
| Administrator | everything, including the event feed and evidence purge | — |
| Teacher | attendance and classroom activity; read courses, students, classrooms | exams, alerts, evidence, changing administration data |
| Exam supervisor | exam sessions, alerts, evidence, reviews | attendance, activity |

The live camera view follows the same split: a teacher sees attendance and activity boxes, a supervisor sees exam boxes. Per-person accounts with login replace shared keys in the next phase; the role checks stay the same.

**Privacy.** Only the attendance agent computes embeddings. Activity and exam agents use anonymous track numbers that reset every run and are never stored. Activity results contain no per-student data at all. Camera passwords in RTSP addresses are masked in every response and log. All sensitive files sit under one private folder.

**Reliability.**

- Each agent run is its own thread with its own camera handle. An exception in one frame is logged and skipped; ten in a row end only that run, with the reason stored and shown on the dashboard.
- Live cameras reconnect automatically with back-off (1 to 30 seconds). Frames older than 2 seconds are never processed.
- After a crash or restart, runs left "running" are closed: attendance moves to review, activity runs end, exams can be restarted.
- Duplicate inserts are absorbed by database savepoints, so a collision cannot undo the rest of a frame's work.

## Deployment

The same code runs in three sizes; only the settings and the hardware change.

| Size | Hardware | Database | Capacity (measured or estimated) |
| --- | --- | --- | --- |
| Pilot: one classroom | one Windows or Ubuntu PC, 4+ CPU cores | SQLite | measured: all three agents on one 1080p camera at about 0.8 s per frame on CPU, so roughly one sample every 2–3 s per agent when all run together |
| Department server | Linux server with one NVIDIA GPU | PostgreSQL | estimated: several classrooms at full sampling rate (to be measured) |
| University | the server above per building, behind the university's reverse proxy (HTTPS) | PostgreSQL | scale by adding servers; events feed the portal |

Models download automatically on first use: InsightFace buffalo\_l (about 280 MB), YOLOX-s (36 MB) and MoveNet Thunder (25 MB). FFmpeg on the PATH is optional: it converts annotated videos to H.264 for browsers and is used by `scripts/inspect_video.py`. Settings come from environment variables or a `.env` file (prefix `SC_`). The dashboard is served by the same process, so no separate web server is needed for a pilot.

## Architecture decisions and roadmap

| Decision | Chosen | Rejected | Reason |
| --- | --- | --- | --- |
| Application shape | modular monolith | microservices | one PC must run it; module boundaries already match future services |
| Face model | InsightFace buffalo\_l, detector 1280 px on camera frames | dlib (original project), antelopev2 | at 36 px faces: 66/69 correct vs 30/69 for dlib; antelopev2 not better and 3x slower |
| Object detector | YOLOX-s via onnxruntime | Ultralytics YOLO | Apache-2.0 instead of AGPL-3.0; no PyTorch install; with the 3-of-5 rule it caught all 4 phone-use periods in a 7-minute test video with no false alerts |
| Pose | MoveNet Thunder ONNX by default, RTMPose optional | RTMPose only | MoveNet is one Apache-2.0 ONNX file from GitHub and runs on onnxruntime; the OpenMMLab download host was unreachable in testing |
| Person tracker | ByteTrack-style (two-stage association, tentative tracks) | IoU tracker of v0.2 | keeps IDs through partial occlusion; one-frame false detections never get an ID |
| Attendance decision | per face track (mean embedding, ≥ 3 frames, score + margin) | per frame (v0.2) | single frames from a high corner camera are too noisy; averaging made recognition possible on the DII recordings |
| Detection on 4 MP CCTV | automatic tiling above 2000 px width | whole frame at 640 px | students at the back were missed at 640 px |
| Dashboard | single HTML/JS file served by FastAPI | React + TypeScript | works today with no Node toolchain or build step; the typed API allows a React client later |
| Agent communication | event table with idempotency keys, polled | RabbitMQ from day one | no extra service for a pilot; producers do not change when a broker is added |
| Head-down threshold | relative to the room's learned median | fixed angle | cameras above head height shift everyone's pitch by about 15° |
| Two exam rules | off by default | on | head turns and neighbours facing each other are usually innocent |

Roadmap:

1. **Pilot in one real classroom.** Label identities on recordings of that camera, measure precision/recall of track recognition, recalibrate thresholds; measure raised-hand and standing accuracy.
2. **Accounts and portal.** Per-person login (university single sign-on), Alembic migrations, implement `UniversityAPIProvider` once the portal API is specified.
3. **Scale.** GPU server, PostgreSQL, one shared observer per camera for activity and exam (today each agent runs its own), tracker tuning and Re-ID for large halls.
4. **Production.** Licensed face model, security review, privacy impact assessment, institutional approval.
