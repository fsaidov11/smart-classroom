# Exam Proctor: technology, functionality and next steps

Smart Classroom v0.4 · 11 December 2026 (updated the same evening)

## What it does

During an exam the system watches the room camera, names each student by face, and raises short,
reviewable events when something on the exam's "not allowed" list happens: a phone, a long look at a
neighbour's screen or paper, repeated glances, looking behind, a stranger, extra people. Each event
comes with a snapshot, a 10-second MP4 clip and a GIF. Mentors see everything live and decide; the
system never decides that someone cheated.

| Page | For | What is on it |
|---|---|---|
| Rooms | admin, mentor | live picture of every DII room camera (DSS), people in view, start an exam there |
| Exam · Live | mentor | annotated live video with names, check-in (who from the list is here, missing, unknown), attention list by score, exam tape with every event |
| Exam · Review | mentor | queue of events with clip, Confirm / Dismiss / More, keyboard C, D, ↓ |
| Exam · Report | mentor, admin | summary, per-student table with camera faces, clips per student, check-in, rules used; CSV and print/PDF |
| Exam · Check-in | mentor | before the exam every student on the list is verified by face (or by the mentor by hand); nothing is flagged until "Start the exam" |
| Exam · Students | mentor | everyone ranked from most to least suspicious; each person's log: check-in, events with clips, decisions, score through the exam |
| Lessons | teacher | attendance by face (unsure faces checked side by side with the photo), finalize, CSV/PDF; class activity summary with one chart |
| Settings | admin | courses, rooms, cameras (DSS channels found automatically) |
| Students | admin | student lists, photos per student, upload by drag and drop, recognition readiness |
| Criteria | admin | what is allowed or not per exam type (computer lab, paper), what is always allowed, what the camera cannot see |

## Technology

| Layer | Technology | Why |
|---|---|---|
| Cameras | Dahua DSS V8 API (login, channel list, StartVideo) → RTSP over TCP, 4 MP, ~18 fps | the university's existing CCTV; no new hardware |
| Video | OpenCV + FFmpeg, a shared camera hub (one connection per camera for all users) | reliable decoding, reconnect with back-off |
| People and objects | YOLOX-s (ONNX, COCO): person, phone, laptop, book; tiled on 4 MP frames | small, Apache-2.0, finds seated students at the back |
| Tracking | ByteTrack-style tracker | keeps the same number on a person through occlusion |
| Faces | InsightFace buffalo_l: SCRFD detector, ArcFace 512-d embeddings, 3D landmarks for head pose | best accuracy on small faces in our benchmark (66/69 at 36 px vs 30/69 for dlib) |
| Identity | per-track average of good faces matched to the exam's student list (score ≥ 0.38, margin ≥ 0.12, 3+ faces), seat memory, mentor naming that also teaches the gallery | never names on a weak match |
| Gaze rules | head yaw/pitch relative to each person's own usual direction; dwell timers, glance counter, neighbour detection | a corner camera makes everyone look "turned"; the personal baseline removes that |
| Scoring | weighted events with decay (15 min), diminishing returns, dismissed events removed | sorts attention, never a verdict |
| Evidence | ring buffer of annotated frames → H.264 MP4 (ffmpeg) + GIF (Pillow), snapshot JPEG | proof a mentor can watch in 10 s |
| Backend | Python 3.13, FastAPI, SQLAlchemy, SQLite (PostgreSQL ready) | one process, simple to install |
| Real time | Server-Sent Events (alerts, state, status), motion-JPEG live view | works in every browser without extra servers |
| Frontend | one HTML file, vanilla JS, IBM Plex Sans/Mono, graphite dark theme (designed with the unslop method) | no build step, fast, calm for long shifts |
| Deployment | run_local.sh (Mac), Dockerfile + docker-compose (server), Cloudflare Tunnel + Access | HTTPS without opening ports |

## Rules added after the first live run

- **Red flag: photographing the screen or paper.** A phone held by a student and pointed at a monitor, laptop or
  paper for ~1 s. Reported as a clear sign of intent to copy, worth 70 points (straight to "look at this"),
  ranked first, double sound. Monitors are now detected (COCO "tv").
- **Sitting close.** Person boxes are merged only above 60 % overlap (was 45 %), faces go to the nearest head
  position, phones to the person whose body actually holds them; when two students are too close to tell, the
  event names both and says to check the clip. Seat memory radius tightened.
- **The mentor is never tracked:** a mentor area drawn per room on the live picture, and "This is the mentor"
  on any person (remembered by face for the exam; their open events are dismissed).
- **Gaze in computer labs:** each person's usual direction is the median of all their samples (students face
  different walls), 10 s warm-up, 90 s cooldown per event and person, no head pose on faces under 24 px.
  The first live run (Lab 1, 11:01–11:08, before this fix) raised 143 events in 7 minutes, mostly
  "looking behind" for students simply facing their own screen; the fix is covered by regression tests.

## Measured

- DSS live stream from this Mac: 2688×1520 at ~18 fps, first frame after ~2 s, no gaps in 20 s, for Lab 1 and Lecture 1.
- One 4 MP frame through the full pipeline: 1.1 s on an Apple M3 Pro CPU (15 people, 9 faces).
- Demo recording (41 s, 10 students): phone detected at 0:17 and linked to the right person; the
  student at the front recognised from the CS301 list (score 0.57); no gaze false alarms; after tuning,
  no "stranger" false alarms.
- 112 automated tests pass (rules, gaze dwell, lab angles, cooldown, check-in, mentor area, red flag, close seating, identity, scoring, API).

## Honest limits

- Gaze rules are tested with unit tests and an honest recording, not yet on a real cheating video.
- Recognition needs good photos: today 2 of 21 CS301 students have the recommended 2+ photos.
- Small faces at the back of a 4 MP corner camera (under ~28 px) are not recognised; those people stay
  "Unknown" or are named by seat.
- The camera cannot see the computer screen, earbuds, smartwatches or whispering.
- On a CPU, one room at ~1 picture per second (this Mac struggles with more). 4+ rooms need a GPU server.
- The photo red flag and close-seating logic are tested with unit tests only, not yet on a staged video.
- Shared keys, not personal accounts (open access on this Mac).

## How to improve it

**Next month**
1. Photos: 2–4 per student, taken in the exam room on the first day (fastest accuracy gain).
2. A staged test video per room (students look at a neighbour, glance, use a phone) to tune the
   thresholds and measure precision and recall.
3. Personal logins for mentors (and Cloudflare Access in front).
4. GPU server on campus; DSS over the LAN (spec in docs/SERVER.md: RTX 4070 Super, 16-core CPU, 64 GB RAM).

**Next term**
5. Screen side: Safe Exam Browser or a small agent on each lab PC that reports app switches; join its
   events with the camera events in one report.
6. Seat plan: draw seats once per room, assign students to seats, so identity and "looking at
   neighbour X" become exact even when faces are small.
7. Second camera per room (front + back) and fuse tracks.
8. Better gaze: an eye-gaze model (L2CS-Net) when faces are big enough, instead of head pose only.
9. Hand/phone pose: detect a phone held under the desk from body keypoints (RTMPose) when the phone
   itself is hidden.
10. Telegram bot for mentors: a message with the GIF for every serious event.

**Later**
11. PostgreSQL, several servers, one dashboard for the whole university.
12. Analytics across exams: which rooms and seats produce events, which rules are often dismissed.
13. Licence review: the InsightFace pretrained weights are for non-commercial research; a commercial
    product needs a licensed or self-trained face model.
