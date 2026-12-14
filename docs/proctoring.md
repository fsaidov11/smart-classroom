# Exam proctoring (v0.4)

Pipeline per sample (2/s): YOLOX (person, phone) -> SCRFD face + 3D head pose (+ ArcFace embedding) -> ByteTrack
-> IdentityBook (name per track) -> rules (phone, extra person, zone) + GazeAnalyzer (dwell, target) -> score -> alert
-> snapshot + MP4 + GIF clip -> DB -> SSE push to /proctor (mentor + admin).

Criteria and weights: `app/proctor/policy.py` (also shown on the Rules tab). The system raises events; a mentor decides.
Production setting: `SC_EXAM_SAMPLE_INTERVAL_S=0.5`. Demo without server: `python scripts/proctor_demo.py video.mp4 --out results/x`.
Page: `/proctor` (mentor key = SC_SUPERVISOR_KEY, admin key = SC_API_KEY).
