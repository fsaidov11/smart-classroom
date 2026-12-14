# Smart Classroom — Technical Specification

Version 0.3 · 10 November 2026

## Introduction

This specification defines Smart Classroom version 0.3: three AI agents (attendance, classroom activity, exam invigilation) on a shared platform, with manual student/course management and analysis of recorded lessons, as implemented and tested on 10 November 2026. Changes from v0.2 and the audit behind them: `docs/v0.3_audit.md`; results on the uploaded recordings: `docs/video_experiments.md`. The companion document *Smart Classroom — System Architecture* explains how the parts fit together; this one lists what each part must do, with the exact rules, data, interfaces and settings.

Requirement IDs: **FR-** functional, **NFR-** non-functional; the prefix after FR names the area (ATT attendance, ACT activity, EXM exam, PLT platform). "Must" is mandatory, "should" is recommended.

| Area | Status |
| --- | --- |
| Attendance: enrollment, reviewed photo import, track-level recognition, video-time window, review (with camera reference), overrides, finalise, CSV, PDF, group photo | working; tested automatically and run on two real lecture recordings; identity accuracy not yet measured (no labels) |
| Student / course / classroom / camera / session management, data providers | working; tested automatically and in the dashboard |
| Classroom activity: facing front, looking down, phones, episodes, annotated video, time windows, report | working; tested automatically and on both lecture recordings |
| Raised hands (MoveNet) | runs on real video; accuracy not yet measured |
| Standing, moving, entering/leaving | experimental, labelled as estimates |
| Exam invigilation: phones, extra people, restricted areas, alerts, evidence, review | working; tested automatically, on a real classroom video and on a 7-minute phone video |
| Exam rules: head turns, neighbours facing each other | experimental; off by default |
| Platform: roles, live view, event feed, retention, failure recovery | working; tested automatically |
| Database upgrade (added columns) | working; tested |
| Per-person accounts, university API implementation, Alembic migrations | planned (phase 2) |

## Technology stack and models

| Layer | Technology | Version tested | Licence |
| --- | --- | --- | --- |
| Language | Python | 3.13 (3.10+ supported) | PSF |
| Web API + dashboard server | FastAPI, Uvicorn | FastAPI 0.161 | MIT, BSD |
| Database access | SQLAlchemy 2; SQLite (pilot) or PostgreSQL (server) | SQLAlchemy 2.1 | MIT |
| Settings | pydantic-settings, `.env` file | 2.x | MIT |
| Video and images | OpenCV (FFmpeg backend for RTSP, MP4, Dahua .dav) | 5.0 | Apache-2.0 |
| Video tools (optional) | FFmpeg / ffprobe: inspection, stream copy, H.264 for annotated videos | 7.x | LGPL/GPL (external program) |
| PDF export | reportlab | 4.x | BSD |
| Model runtime | onnxruntime (CPU or CUDA) | 1.29 | MIT |
| Dashboard | single HTML page, vanilla JavaScript | — | — |
| Tests | pytest | 9.1 | MIT |

| Model | Used for | Size | Licence |
| --- | --- | --- | --- |
| InsightFace buffalo\_l: SCRFD-10G detector | finding faces | part of 280 MB pack | code MIT; **weights non-commercial research** |
| InsightFace buffalo\_l: ArcFace ResNet-50 (WebFace600K) | 512-number face embeddings (attendance only) | same pack | same |
| InsightFace buffalo\_l: 3D 68-point landmarks | head pitch and yaw | same pack | same |
| YOLOX-s (COCO) | people, phones, laptops, books | 36 MB | Apache-2.0 |
| MoveNet SinglePose Thunder (default pose) | body keypoints: raised hands, standing | 25 MB | Apache-2.0 |
| RTMPose-m via rtmlib (optional) | body keypoints, alternative backend | about 50 MB | Apache-2.0 |

The buffalo\_l weights are fine for a university project but need a licence or a replacement model before commercial or production use. The face engine is one interface (`FaceEngine.detect`), so a replacement changes one file.

## Functional requirements

**Attendance**

| ID | Requirement |
| --- | --- |
| FR-ATT-1 | An administrator must register, edit, deactivate and (when the student has no attendance history) delete students with a unique student number, and enroll them in several courses; deletion removes photos and embeddings. |
| FR-ATT-1a | Photo import must stage photos, check each one (unreadable, no face, too small, several faces, duplicate, already enrolled, name/face mismatch) and store nothing until an administrator confirms a decision per photo; file names only propose a student. |
| FR-ATT-1b | Students and courses must be manageable without any university system; a university provider, when implemented, must sync into the same tables without duplicates and without deleting attendance. |
| FR-ATT-2 | A reference photo must show exactly one face, at least 80 px wide and sharp; rotated photos are retried. A photo that matches a *different* registered student must be refused unless forced. |
| FR-ATT-3 | Bulk import from a folder of portal photos ("Surname Firstname.jpg", extras "Name(1).jpg") must report problem photos, warn when two photos of one student differ, link a face to an existing student instead of duplicating, and skip photos already imported. |
| FR-ATT-4 | A teacher must start attendance for a session with one action; the window is configurable (default 10, maximum 60 minutes) and can be stopped early. |
| FR-ATT-5 | Faces must only be compared with students enrolled in the session's course. |
| FR-ATT-6 | A student must be marked present only after a face track of at least 3 observations is accepted (track mode) or 2 accepted sightings (frame mode); uncertain matches must go to a review queue with the face crop; unknown people must never be added. |
| FR-ATT-6a | For a recorded video, the window must be measured in video time and recognition times reported as recording clock + video offset. |
| FR-ATT-6b | A teacher confirming a review may store that camera face as an extra reference for the student. |
| FR-ATT-7 | The system must keep at most one attendance record per student per session and must never overwrite a teacher's manual decision. |
| FR-ATT-8 | Finalising must be refused while reviews are open; unrecognised students may then be marked absent. |
| FR-ATT-9 | A teacher must be able to add a classroom or group photo to mark recognised students. |
| FR-ATT-10 | Attendance must be downloadable as CSV that opens correctly in Excel (UTF-8 with BOM) and as PDF, with status, first recognized at, video time, similarity and verification per student. |

**Classroom activity**

| ID | Requirement |
| --- | --- |
| FR-ACT-1 | A teacher must start and stop analysis for a session, choosing the lesson length (up to 180 min) and the period length (1, 5 or 10 min). |
| FR-ACT-2 | Per period the system must report people in view, share of faces visible, share facing the front, share looking down, people with a visible phone, and raised hands. |
| FR-ACT-3 | An indicator that cannot be measured must be shown as "not measured", never as zero. |
| FR-ACT-4 | Periods with fewer than half of the faces visible must be marked low-visibility and left out of the lesson summary. |
| FR-ACT-5 | Results must be class-level only; no student is identified or stored. |
| FR-ACT-6 | Every report must state its limitations, including that indicators are not measures of attention or learning, and label each indicator observed / estimated / experimental / unsupported. |
| FR-ACT-7 | Runs must store episodes (phone visible, hand raised, standing) with start, end and duration, and may write an annotated video. |
| FR-ACT-8 | A session may use a recorded video instead of the live camera. |

**Exam invigilation**

| ID | Requirement |
| --- | --- |
| FR-EXM-1 | A supervisor must create an exam session with code, room, supervisor, duration, rules, evidence on/off and retention days. |
| FR-EXM-2 | The system must detect: phone visible, more people than expected, person in a restricted area; and, only when switched on, repeated head turns and neighbours facing each other. |
| FR-EXM-3 | Every rule must require the event to persist over several samples, and repeat alerts must be limited by a cooldown. |
| FR-EXM-4 | An alert must hold type, time, confidence, a neutral factual description, review status and, if enabled, an evidence snapshot. |
| FR-EXM-5 | The supervisor must record one of: event happened, camera was wrong, not relevant, escalate; with name and optional comment. |
| FR-EXM-6 | The system must never describe an alert as cheating or misconduct. |
| FR-EXM-7 | Evidence must be deleted after the retention period; every evidence view must be logged. |
| FR-EXM-8 | The alert report must be available as JSON and CSV. |
| FR-EXM-9 | An exam session may use a recorded video and may write an annotated video. |

**Platform**

| ID | Requirement |
| --- | --- |
| FR-PLT-1 | Every API call must carry an access key mapped to a role: administrator, teacher or exam supervisor. |
| FR-PLT-2 | Cameras (RTSP, webcam or video file) must be registered with a health check; passwords must never be returned. |
| FR-PLT-3 | Several agents must be able to use one camera at the same time over one connection. |
| FR-PLT-4 | The dashboard must show a live view with the boxes of the agents the user's role may see. |
| FR-PLT-5 | Every agent output must be published once to an event feed that integrations can poll. |
| FR-PLT-6 | Every change to data must be written to an audit log. |

## Algorithms

**Face detector input size.** Close-up images (longest side up to 1000 px) are detected at 640 px; camera frames at `min(SC_CAMERA_DET_SIZE, frame size)`, default 1280 px. One size for both fails: at 640 a 1080p frame shrinks a 36 px face to 12 px, and at 1280 a portal photo's face becomes too large for the detector.

**Quality gate (camera faces).** A face is used only if its shorter side is at least 36 px, its detection score at least 0.60 and the variance of the Laplacian of its crop at least 30. Enrollment photos need 80 px, score 0.70 and variance 45.

**Track-level recognition (default).** Faces that pass the quality gate are tracked between samples (IoU ≥ 0.2, centre-distance fallback, dropped after 3 missed samples). Each track keeps the sum of its L2-normalised embeddings (first 60 frames) and its largest, clearest crop. From the 3rd observation, the normalised mean embedding is scored against the course gallery with the formula below:

| Condition | Decision |
| --- | --- |
| best ≥ 0.40 and margin ≥ 0.20 | accept → present (once per student); if another live track is already this student → review ("seen twice") |
| best ≥ 0.28 and margin ≥ 0.10 | review (weak match / similar to another student), re-written only when the score improves |
| otherwise | unknown; nobody is marked |

**Recognition decision (frame mode, photos).** For a face embedding e and the course gallery, each student's score is the best cosine similarity over that student's reference photos:

```latex
s_k = \max_{j} \; e \cdot r_{k,j} \qquad \text{margin} = s_{(1)} - s_{(2)}
```

| Condition | Decision |
| --- | --- |
| best ≥ 0.45 and margin ≥ 0.05 | accept: count a sighting; 2 sightings = present |
| best ≥ 0.45 and margin < 0.05 | review ("looks similar to another student") |
| 0.30 ≤ best < 0.45 | review ("weak match") |
| same student accepted twice in one frame | weaker face to review |
| best < 0.30 | ignore (not enrolled or a stranger) |

**Activity indicators** (per visible face; baseline = median pitch of all faces seen in the run, −12° until 10 faces have been seen):

- facing the front: |yaw| ≤ 30° and pitch ≥ baseline − 25°
- looking down: pitch < baseline − 25°
- phone event: phone box centre inside the person box (enlarged 15 %) for ≥ 2 consecutive samples
- raised hand: wrist above the highest of nose and eyes by 30 % of shoulder width, and elbow above shoulder; keypoint confidence ≥ 0.3, otherwise unknown

**Exam rules** (1 sample per second; cooldown 60 s per rule and person or place):

| Rule | Parameters (default) |
| --- | --- |
| Phone visible | phone score ≥ 0.30 in ≥ 3 of the last 5 samples; keyed by person, or by a 6 × 4 image grid cell when no person is near |
| More people than expected | people > expected + tolerance (0) for 5 consecutive samples |
| Restricted area | the bottom-centre of a person box inside a zone (normalised x1, y1, x2, y2) for 3 consecutive samples |
| Repeated head turns (off) | ≥ 4 starts of a turn past 45° within 60 s by one person |
| Neighbours facing each other (off) | face centres closer than 2.5 face widths; left person yaw > +20° and right person yaw < −20°; 5 consecutive samples |

Yaw sign was verified on the test video: negative yaw means the head is turned toward the image's left.

**Person detection on large frames.** Frames 2000 px or wider are additionally detected in overlapping tiles and merged with non-maximum suppression (`SC_DETECTOR_TILES=auto`); person score threshold 0.25, so partly hidden students reach the tracker.

**Tracking (ByteTrack-style).** Each track is predicted with damped constant velocity. Detections with score ≥ 0.5 are matched first by IoU ≥ 0.2 (greedy, best pairs first; centre-distance fallback ≤ 0.6 box widths for similar sizes); remaining tracks are then matched to detections with score 0.2–0.5 by IoU ≥ 0.3. Unmatched high-score detections start tentative tracks, confirmed after 2 hits; tentative tracks die after one miss, confirmed tracks after 10. Track numbers are anonymous and reset for every run.

**Standing (experimental).** With hip, knee and shoulder keypoints ≥ 0.3 confidence: thigh drop / torso length ≥ 0.70 → standing, ≤ 0.40 → seated, otherwise unknown. **Moving (experimental):** foot point travels ≥ 0.6 box heights within a period. **Entering / leaving (experimental):** a confirmed track first seen, or lost, within 3 % of the image edge or inside a door zone, after a 20 s warm-up.

**Episodes.** Per anonymous track, an event (phone, hand, standing) seen in ≥ 2 consecutive samples opens an episode; a gap of more than 1 sample closes it; start, end, samples and duration are stored.

## Data model

15 tables. Every table has an integer `id` primary key; times are stored with time zone.

| Table | Key fields | Constraints and notes |
| --- | --- | --- |
| students | student\_number, full\_name, institution, active, data\_source, external\_id | student\_number unique |
| face\_embeddings | student\_id, vector (512 × float32), dim, model\_name, det\_score, image\_path, origin (photo / camera\_confirmed), face\_px, quality\_note | biometric data; deleted with the student; compared only within one model\_name |
| courses | code, name, teacher\_name, term, classroom\_id, active, data\_source, external\_id | code unique |
| enrollments | course\_id, student\_id, data\_source | unique (course\_id, student\_id) |
| cameras | name, source (RTSP URL, webcam index or file path), active | name unique; source masked in every response |
| classrooms | name, code, building, active, camera\_id (optional) | name unique |
| class\_sessions | course\_id, classroom\_id, title, video\_path, recording\_started\_at, status, window\_minutes, attendance\_started\_at / ended\_at, finalized\_at, frames\_processed, faces\_seen, faces\_rejected\_quality, last\_error | status: scheduled → running → reviewing → finalized |
| attendance\_records | session\_id, student\_id, status, method, similarity, recognized\_at, video\_time\_s, note | unique (session\_id, student\_id); status present / absent / excused; method auto / review / manual / finalize |
| recognition\_reviews | session\_id, candidate\_student\_id, similarity, second\_similarity, reason, crop\_path, embedding, model\_name, video\_time\_s, observations, status | status pending / confirmed / rejected / superseded |
| activity\_runs | session\_id, status, window\_s, samples, pose\_enabled, source, episodes (JSON), annotated\_video\_path, last\_error | status running / finished / failed |
| activity\_windows | run\_id, start\_s, end\_s, data (JSON summary) | class-level numbers only |
| exam\_sessions | exam\_code, course\_id, classroom\_id, video\_path, recording\_started\_at, annotated\_video\_path, supervisor\_name, duration\_minutes, rules (JSON), keep\_evidence, evidence\_retention\_days, status, samples, last\_error | status scheduled / monitoring / ended |
| exam\_alerts | exam\_id, camera\_id, type, video\_time\_s, confidence, description, evidence\_path, status, reviewer, review\_comment, reviewed\_at | status pending / event\_confirmed / false\_positive / dismissed / escalated |
| agent\_events | agent, type, key, payload (JSON) | key unique: idempotent publishing |
| audit\_log | action, entity, entity\_id, detail (JSON) | append only |

## API specification

64 operations under `/api`, JSON unless noted. Every call except `/api/health` needs the header `X-API-Key`. Full request and response schemas are generated live at `/docs`. Roles: A = administrator, T = teacher, S = exam supervisor (administrators can call everything).

| Method | Path | Roles | Purpose |
| --- | --- | --- | --- |
| POST, GET | /students | write A; read all | register / list students (`active`, `q` filters) |
| GET, PATCH, DELETE | /students/{id} | write A; read all | detail with quality warnings and courses / edit, deactivate / delete (`confirm`=student number; refused with attendance history) |
| GET, POST, DELETE | /students/{id}/faces | write A; read all | list, add (upload photo), erase all biometrics |
| DELETE | /students/{id}/faces/{face\_id} | A | delete one reference |
| GET | /students/{id}/faces/{face\_id}/image | A | reference photo |
| POST | /imports | A | stage photos (multipart `files`), returns per-photo checks and proposals |
| GET, DELETE | /imports/{batch} | A | read / discard a staged batch |
| GET | /imports/{batch}/photos/{index} | A | staged photo |
| POST | /imports/{batch}/confirm | A | apply per-photo decisions (new / existing / skip), optional course |
| POST, GET | /courses | write A; read all | create / list courses |
| PATCH | /courses/{id} | A | edit term, classroom, teacher, active |
| POST | /courses/{id}/enrollments | A | enroll students |
| DELETE | /courses/{id}/enrollments/{student\_id} | A | remove from course (attendance kept) |
| GET | /courses/{id}/students | all | course roster |
| POST, GET | /cameras | write A; read all | register / list cameras (address masked) |
| GET | /cameras/{id}/health | all | open the stream and read one frame |
| PATCH | /cameras/{id} | A | rename, change address, switch off |
| POST, GET | /classrooms | write A; read all | rooms and their camera |
| PATCH | /classrooms/{id} | A | code, building, camera, active |
| POST, GET | /sessions | T | create / list class sessions (optional `video_path`, `recording_started_at`) |
| PATCH | /sessions/{id} | T | edit title, time, video, recording clock |
| POST | /sessions/{id}/video | T | upload a recording (multipart `video`) |
| POST | /sessions/{id}/attendance/start, /stop | T | open or close the recognition window |
| POST | /sessions/{id}/attendance/photo | T | attendance from an uploaded photo (multipart) |
| GET | /sessions/{id}/attendance | T | roster with states, counts and pipeline numbers |
| PUT | /sessions/{id}/attendance/{student\_id} | T | manual present / absent / excused |
| GET | /sessions/{id}/reviews | T | open reviews |
| GET | /reviews/{id}/crop | T | review face crop (JPEG) |
| POST | /reviews/{id}/resolve | T | confirm or reject; `add_reference` keeps the camera face |
| POST | /sessions/{id}/finalize | T | lock the list |
| GET | /sessions/{id}/attendance.csv, .pdf | T | CSV / PDF export |
| POST | /sessions/{id}/activity/start, /stop | T | run classroom activity analysis (`annotated_video`, `door_zones`) |
| GET | /sessions/{id}/activity | T | runs, periods, episodes, summary, limitations, indicator status |
| GET | /sessions/{id}/activity/runs/{run}/video | T | annotated video (MP4) |
| POST, GET | /exams | S | create / list exam sessions |
| GET | /exams/{id} | S | one exam session |
| POST | /exams/{id}/monitor/start, /stop | S | run exam monitoring (`annotated_video`) |
| GET | /exams/{id}/video | S | annotated video (MP4) |
| GET | /exams/{id}/alerts | S | alerts; filters `status`, `after_id` |
| GET | /alerts/{id}/evidence | S | evidence image (JPEG); view is logged |
| POST | /alerts/{id}/review | S | record a decision |
| GET | /exams/{id}/report, /report.csv | S | counts by type and status; CSV |
| GET | /me | all | the caller's role |
| GET | /system/status | T, S | models in use, cameras streaming |
| GET | /cameras/{id}/snapshot.jpg | T, S | live view; `agent` selects one layer, limited by role |
| GET | /events | A | event feed; `after_id`, `agent`, `limit` |
| POST | /admin/purge-evidence | A | delete expired evidence now |
| GET | /health | none | liveness check |

Errors use HTTP status codes with a plain-language `detail`: 401 missing or wrong key, 403 wrong role, 404 not found, 409 not allowed in the current state (for example finalising with open reviews), 413 file too large, 422 invalid input or unusable photo.

## Configuration reference

All settings are environment variables (or lines in `.env`) with the prefix `SC_`.

| Setting | Default | Meaning |
| --- | --- | --- |
| SC\_API\_KEY / SC\_TEACHER\_KEY / SC\_SUPERVISOR\_KEY | change-me / none / none | access key per role |
| SC\_DATABASE\_URL | sqlite:///./data/smart\_classroom.db | database; PostgreSQL URL for a server |
| SC\_DATA\_DIR / SC\_MODEL\_DIR | ./data / ./models | private files / downloaded detector models |
| SC\_INSIGHTFACE\_MODEL | buffalo\_l | face model pack |
| SC\_CAMERA\_DET\_SIZE | 1280 | face detector input for camera frames |
| SC\_INSIGHTFACE\_CTX\_ID | −1 | −1 CPU, 0 first GPU |
| SC\_RECOGNITION\_MODE | track | track (face tracks) or frame (v0.2 rule) |
| SC\_TRACK\_ACCEPT\_THRESHOLD / \_MARGIN | 0.40 / 0.20 | track accept rule |
| SC\_TRACK\_REVIEW\_THRESHOLD / \_MARGIN | 0.28 / 0.10 | track review rule |
| SC\_TRACK\_MIN\_OBSERVATIONS | 3 | frames before a track is decided |
| SC\_ACCEPT\_THRESHOLD / SC\_REVIEW\_THRESHOLD / SC\_MIN\_MARGIN | 0.45 / 0.30 / 0.05 | frame-mode decision rule (photos) |
| SC\_MIN\_HITS | 2 | frame mode: sightings before present |
| SC\_MIN\_FACE\_PX / SC\_MIN\_DET\_SCORE / SC\_MIN\_BLUR\_VAR | 36 / 0.60 / 30 | quality gate |
| SC\_SAMPLE\_INTERVAL\_S | 1.0 | attendance sampling |
| SC\_DEFAULT\_WINDOW\_MINUTES / SC\_MAX\_WINDOW\_MINUTES | 10 / 60 | attendance window |
| SC\_YOLOX\_MODEL | yolox\_s | or yolox\_m |
| SC\_DETECTOR\_TILES | auto | auto: tiles for frames ≥ 2000 px wide; true / false |
| SC\_POSE\_BACKEND | movenet | movenet, rtmlib or none |
| SC\_ACTIVITY\_SAMPLE\_INTERVAL\_S / SC\_ACTIVITY\_MAX\_MINUTES | 2.0 / 180 | activity sampling and limit |
| SC\_FACING\_FRONT\_MAX\_YAW / SC\_HEAD\_DOWN\_PITCH\_DROP | 30 / 25 | activity indicator angles (degrees) |
| SC\_MIN\_CONSECUTIVE\_SAMPLES | 2 | activity event persistence |
| SC\_EXAM\_SAMPLE\_INTERVAL\_S / SC\_EXAM\_ALERT\_COOLDOWN\_S | 1.0 / 60 | exam sampling and default cooldown |
| SC\_DEFAULT\_EVIDENCE\_RETENTION\_DAYS | 30 | exam evidence retention |
| SC\_KEEP\_ENROLLMENT\_IMAGES / SC\_DELETE\_REVIEW\_CROPS\_ON\_FINALIZE | true / true | image retention |
| SC\_MAX\_FACES\_PER\_STUDENT | 10 | reference photos per student |

Per-exam rule parameters (persistence, zones, enabled rules) are set when the exam session is created, not globally.

## Non-functional requirements

| ID | Requirement | Status |
| --- | --- | --- |
| NFR-1 Accuracy | Wrong automatic attendance marks must stay near zero; uncertain faces go to review. | 0 wrong marks in the portal-photo benchmark and the Intel classroom video; on the DII lecture recordings not yet measurable (no identity labels; verification sheets prepared) |
| NFR-2 Performance | One CPU PC must run all three agents on one 1080p classroom camera. | measured: about 0.8 s per frame on 1080p (v0.2); on 4 MP recordings with 2 CPU cores 2.4–3.2 s per attendance frame and 2.3–3.1 s per activity sample, so live 4 MP use needs fewer samples or a GPU |
| NFR-3 Responsiveness | Attendance decisions should appear on the dashboard within about 5 s of a face being seen. | dashboard refreshes every 3 s during a window |
| NFR-4 Reliability | A failure in one agent or camera must not stop another agent or the API; interrupted runs must be recovered at restart. | tested: isolated threads, reconnect with back-off, startup recovery |
| NFR-5 Security | Role-based access on every endpoint; constant-time key comparison; credentials never shown; evidence access logged. | implemented and tested; per-person login is phase 2 |
| NFR-6 Privacy | Only attendance identifies people; activity data is class-level; biometrics erasable per student; retention enforced. | implemented and tested |
| NFR-7 Maintainability | Each model behind one interface; each agent in its own module; rules testable without models. | 62 automated tests run in about 15 s without cameras or models |
| NFR-8 Portability | Windows for development, Linux for deployment, Python 3.10–3.13, no compiler needed. | tested on Linux with Python 3.13; Windows setup documented |
| NFR-9 Usability | Plain-language dashboard usable on a phone; every error says what to do. | screenshots checked at 1280 and 390 px width |

## Testing and validation

The platform passes 62 automated tests, and all three agents were run with the real models on the two uploaded lecture recordings and the exam clip (`docs/video_experiments.md`). Whether each automatic recognition is the right student has not been measured yet: the recordings have no identity labels. That check, with the verification sheets, is the first pilot task.

**Automated tests** (pytest, about 15 s, no camera or model needed: a scripted fake engine and in-memory video):

| Area | Tests | What they prove |
| --- | --- | --- |
| Recognition rules | 11 | accept / review / reject, margin, best of several photos, quality gate, password masking, video sampling |
| Attendance workflow (frame mode) | 11 | 2-sighting rule, no duplicates, manual decisions win, review queue, finalise, CSV, enrollment checks, erasure |
| Activity and exam rules, platform | 21 | shares, room-relative head-down, persistence, low visibility, "not measured", raised-hand geometry, exam rules, API workflows, roles, event feed, photo attendance, portal import, evidence retention |
| v0.3 | 18 | track-mode acceptance and review, 3-observation rule, video-time window and recording clock, missing-video error, camera reference on confirm, CSV/PDF, student edit/deactivate/delete policy, single-face delete, courses/classrooms/cameras, admin-only photos, photo import review and discard, provider sync, ByteTrack, episodes, standing geometry, v0.2 database upgrade, recorded video with annotated output for exam and activity |
| Pose plug-in | 1 | rtmlib integration with a stand-in RTMPose model |

**Uploaded lecture recordings** (Dahua 4 MP ceiling-corner camera, HEVC `.dav`; 21 enrolled students): software engineering, 4.5 min: 7 present automatically, 1 for review; AI / machine learning, first 10 min: 11 present, 1 for review; 2.4–3.2 s per frame on 2 CPU cores. Activity: phones and raised arms matched real events on inspection (phones mostly lying on desks; raised arms were stretches); the experimental standing estimate marked seated students as standing and is not reliable on this camera. Exam clip (720p, 41 s): whole-frame detection raised 4 alerts, all for a phone lying on a desk, and missed the phone held in the hand; with tiled detection 5 alerts, including both moments the phone was in the hand, and no alert on anything other than a phone.

**Face model benchmark.** Gallery: one portal photo per student. Probes: the same faces pasted into 1080p frames at fixed widths with tilt, dim light, blur, noise and JPEG compression. Probes come from the gallery photos, so absolute numbers are optimistic; the comparison between models is fair.

![Face model benchmark](img/face_model_benchmark.png)

The closest pair of different students scored 0.30 with buffalo\_l, well below the 0.45 accept threshold. antelopev2 was no better and took 3 times longer.

**Real classroom video** (Intel sample video, CC BY 4.0, 33 s, 4 people, all three agents at once): attendance 4 of 4 present, 0 wrong; activity 4 periods, faces visible 96–100 %; exam 2 alerts, one of them caused by a restricted zone drawn over a student's desk, which the evidence image made obvious.

**Phone detection** (7-minute video with people texting and calling): single frames, YOLOX-s found 2 of 8 hand-labelled phones with 0 false alarms in 16 frames. With the 3-of-5 rule, every one of the 4 phone-use periods raised an alert and nothing else did. A tiled variant found 7 of 8 single phones but added about 7 false alerts, so it is off by default.

## Installation and operation

1. Install Python 3.10 or newer (3.13 tested). No C++ compiler is needed.
2. In the project folder: create a virtual environment, then `pip install -r requirements.txt -r requirements-ai.txt`.
3. Run `python -m pytest`: 62 tests, about 15 s, no camera or model needed.
4. Copy `.env.example` to `.env` and set three long random keys: administrator, teacher, supervisor.
5. Start: `uvicorn app.main:app --host 0.0.0.0 --port 8000`. Dashboard at `/`, API documentation at `/docs`.
6. Import students: dashboard → Administration → Import photos (review per photo), or `python -m app.attendance.portal_import Photos --course CS301 --course-name "Computer Vision"` (try `--dry-run` first).
7. As administrator: register the camera, check `/cameras/{id}/health`, create the classroom with that camera.
8. Calibrate on the real camera with `scripts/calibrate.py` before trusting automatic attendance.
9. Recorded lessons: `python scripts/inspect_video.py lecture.dav` checks the file and prints the recorder clock; create the session with that video (dashboard → New session → Upload a recording) and the clock time.

**Camera placement** decides accuracy more than the model: front of the room, facing the students, about 2–2.5 m high, 1080p main stream, no window behind the students, faces at least 40 px wide. "Facing the front" assumes this placement.

**Moving from the original capstone app.** Its database holds 128-number dlib encodings, which cannot be converted. Re-import the portal photos with step 6; courses are recreated by the same command. Old attendance CSV exports remain valid records.

## Limitations, risks and open questions

| Risk or limitation | Effect | Mitigation |
| --- | --- | --- |
| Accuracy not yet measured on the university's own camera | thresholds may be too strict or too loose there | label identities on a recording (verification sheet) and recalibrate before relying on automatic marks |
| Track thresholds set without labelled identities | some accepted tracks could be the wrong student | teacher reviews the list; label a recording and recalibrate (see `docs/video_experiments.md`) |
| Benchmark probes come from the enrollment photos | real accuracy will be lower than the benchmark | real classroom test; several reference photos per student; confirmed camera faces as extra references |
| Raised-hand accuracy unmeasured | the indicator may miss or invent hands | stays "experimental" until measured |
| Standing / moving / entering estimates | unvalidated, can be wrong when desks hide legs or tracks break | shown as experimental, never used for decisions |
| Small phones at the back of large halls | missed phone alerts | tiled detection or YOLOX-m on a GPU; a second camera; measure in the real hall |
| buffalo\_l weights are non-commercial | blocks commercial or production use | licence agreement or a replacement model behind the same interface |
| Shared role keys | no record of which teacher acted | per-person accounts in phase 2 |
| Only additive database upgrades | renames or type changes need a manual step | Alembic in phase 2 |
| CPU capacity | about 2–3.5 s per attendance frame on a 4 MP recording with 2 CPU cores | GPU, or fewer samples per second, for more than one classroom |
| Printed photos or screens held up | could be counted as present | anti-spoofing is out of scope; teacher review and the 3-observation rule reduce it |
| Legal and ethical approval | biometric processing of students needs consent | university approval, student information, manual marking as the alternative |

Open questions:

- [ ] Does the university portal offer an API or an export for student photos and course lists? (The platform no longer depends on it.)
- [ ] Can someone who knows the students label who is who on the two recordings, so recognition accuracy can be measured?
- [ ] Which classrooms and cameras join the pilot, and where are the cameras mounted?
- [ ] Which exam rules does the institution permit, and what evidence retention period applies?
