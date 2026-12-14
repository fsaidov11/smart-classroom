# Model evaluation

All numbers below were measured on 27 October 2026 on a CPU (no GPU). Scripts are in `scripts/`.

## 1. Face recognition: dlib (original project) vs ArcFace (new)

**Data.** The class's 23 portal photos (21 students; two students have two photos).

**Method.** Gallery = one portal photo per student. Probes = synthetic 1080p "classroom frames":
all 23 faces pasted on a grid at a fixed face width, each with random tilt (±12°), dim/contrast
lighting, camera blur, sensor noise and JPEG quality 60. Three frames per face width (69 faces).
Each model used its own deployed decision rule:
dlib: distance ≤ 0.50 and margin ≥ 0.08 (original project);
ArcFace: cosine ≥ 0.45 and margin ≥ 0.05 (new platform).

| Face width | dlib HOG + ResNet (current) | buffalo_l, detector 640 | **buffalo_l, detector 1280 (chosen)** | antelopev2, detector 1280 |
|---|---|---|---|---|
| 90 px | 61/69 | 69/69 | **69/69** | 69/69 |
| 60 px | 63/69 | 69/69 | **69/69** | 69/69 |
| 45 px | 51/69 | 69/69 | **69/69** | 69/69 |
| 36 px | 30/69 | 65/69 | **66/69** | 67/69 |
| 28 px | 4/69 | 49/69 | **55/69** | 49/69 |
| 22 px | 0/69 | 2/69 | **12/69** | 9/69 |
| Wrong person accepted | 0 | 0 | **0** | 0 |
| Closest pair of *different* students | distance 0.52 | similarity 0.30 | 0.30 | 0.37 |
| Time for the whole test (CPU) | 66 s | 85 s | 96 s | 315 s |

Faces not counted as correct were either not detected or sent to "teacher review"; no model
marked a wrong student present.

**Decision.** buffalo_l with the detector run at 1280 px on camera frames (640 px for photos).
antelopev2 is not more accurate here, is 3x slower and separates students slightly worse.

**Limitation.** Probes come from the same photos as the gallery (except the two second photos),
so absolute accuracy is optimistic. Real accuracy must be measured on footage from the actual
classroom camera with `scripts/calibrate.py`. The *comparison* between models is fair.

## 2. End-to-end run on real classroom video (all three agents at once)

**Data.** `classroom.mp4` from Intel's public sample videos (CC BY 4.0,
github.com/intel-iot-devkit/sample-videos): 33 s, 1920x1080, front camera, 4 people at desks,
one walks to the flipchart (6–15 s), one raises a hand (≈18 s), one stands up and changes seat
(21–24 s).

**Setup.** The video was registered as the classroom camera. Attendance (10-minute window, 1
sample/s), classroom activity (10 s periods, 1 sample/2 s) and exam monitoring (1 sample/s,
expected 4 people, a restricted zone, head turns and interaction rules switched on) were started
together through the API with the real models. For attendance, each person's face embedding
was taken from the frame at 30 s; recognition was then run over the whole clip.

| Agent | Result |
|---|---|
| Attendance | 4/4 present, similarity 0.67–0.90, 0 wrong, 0 reviews; 132 faces seen, 3 rejected as too small/blurry |
| Classroom activity | 4 periods, 4 people, faces visible 96–100 %, facing front 90–100 %, looking down 0 %, phones 0; raised hand *not measured* (pose plug-in off) |
| Exam monitoring | 2 alerts with evidence: "person in restricted area" at 0:02 (the zone drawn for the test also covered that student's own desk, a configuration mistake the evidence image makes obvious) and "repeated head turns" at 0:18 (student turning toward the raised hand) |
| Platform | 3 agents shared 1 camera, no errors; live view, event feed (4 + 4 + 2 events) and role checks worked |
| Speed | 83 agent-frames in 110 s on CPU (about 0.8 s for one frame through the observer) |

The tracker kept the walking person's number (#2) through the whole walk. Head pitch for people
looking normally at the front is about −15° (camera above head height), which is why
"looking down" is measured relative to each room's own typical pitch.

**Head-yaw sign** (needed by the "neighbours facing each other" rule) was checked on this video:
negative yaw = head turned toward the image's left.

## 3. Phone detection (exam rule)

**Data.** `driver-action-recognition.mp4` from the same repository: 7 min, 1080p, people
texting and calling inside a car (close range, varied angles).

**Single frames.** 24 evenly spaced frames labelled by hand (8 with a visible phone).

| Detector | Phones found | False alarms (16 frames without a phone) |
|---|---|---|
| YOLOX-s (default) | 2/8 | 0 |
| YOLOX-m | 4/8 | 0 |
| YOLOX-s + 2x2 tiles | 7/8 | 4 |

**With the exam rule** (phone in ≥ 3 of 5 consecutive samples, 1 sample/s, 20 s cooldown) over the
whole video:

| Detector | Phone-use periods with an alert (of 4) | Alerts outside phone-use periods |
|---|---|---|
| YOLOX-s (default) | 4 | 0 |
| YOLOX-m | 4 | 0 |
| YOLOX-s + tiles | 4 | ~7 |

**Decision.** YOLOX-s by default: single frames miss many phones, but a phone in use stays
visible for seconds, and the temporal rule catches every episode with no false alerts. Tiling
is available (`SC_DETECTOR_TILES=true`) for large halls where phones are tiny, at the cost of
more false alerts. This video is close-range; phones at the back of an exam hall are smaller,
so measure on your own room before relying on it.

## 4. Raised-hand plug-in

RTMPose (rtmlib) could not be downloaded in the test environment. The integration was tested
with a stand-in ONNX model that has RTMPose's exact input/output signature
(`tests/test_pose_plugin.py`): keypoints come back in frame coordinates and a raised arm is
recognised. **Pose accuracy itself has not been measured**; do this on your own footage after
enabling `SC_POSE_BACKEND=rtmlib`.
