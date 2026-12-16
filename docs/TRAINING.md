# Training our own models

Today the system uses general models (COCO person/phone detector, face and pose models) plus hand-written
rules. They make the mistakes seen in room 403 in December 2026: calculators as phones, a bag as a person, a
student's feet as a second student, talking raised for students sitting alone, track numbers changing.
Our own data from DII cameras fixes these better than more rules.

## 1. Collect (weeks 1-2)

- Every exam is already recorded (`data/private/recordings/exam_<id>`, video + sound, 90 days).
- Every mentor decision is training data: **Confirm** = a real example, **Dismiss** = a false alarm.
  Export events with their clips from the report (CSV + clips).
- Stage short scenes in rooms 403/404 with volunteers (with written consent): phone in the lap, photo of
  the paper, talking in turns, whispering, standing, swapping seats, mentor walking, calculators, bags.
- Keep it private: faces of real students never leave the DII computer; blur faces in anything shared.

## 2. Label (weeks 2-4)

- Tool: CVAT or Label Studio (free, run locally).
- Objects (boxes): `person`, `phone`, `calculator`, `bag`, `bottle`, `paper`, `laptop`. 1-2 frames per second
  of video is enough. Start with ~1,500 images from our own cameras.
- Actions (short clips, 2-4 s): `talking`, `not_talking`, `phone_use`, `writing`, `standing`.
- Two people label the same 10% to check they agree.

## 3. Train (weeks 4-6)

1. **Object detector:** fine-tune a COCO-pretrained YOLO on our classes (calculator vs phone, bag vs person).
   Biggest win, least work. Export to ONNX/CoreML for the Mac.
2. **Re-identification (stable IDs):** add an appearance model (OSNet) to the tracker, as BoT-SORT does,
   so a student keeps the same number and name after being hidden.
3. **Talking:** an audio-visual active speaker model (TalkNet) on face crops plus the room microphone, or a
   small classifier on our own `talking` / `not_talking` clips.

## 4. Check (always)

- Keep a fixed test set (exams 41, 46, 49 and staged scenes) that is never trained on.
- Measure per event type: how many real events were caught, how many alarms were false.
  Replay: run a recording through the same models and rules offline and compare the events.
- A new model replaces the old one only if it is better on the test set.

## Links

- Ultralytics YOLO training: https://docs.ultralytics.com/modes/train/
- Ultralytics tracking (ByteTrack, BoT-SORT): https://docs.ultralytics.com/modes/track/
- Roboflow tutorial, YOLOv8 on a custom dataset: https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/
- Video: YOLO11 custom dataset, step by step (Roboflow): https://classcentral.com/course/youtube-yolo11-how-to-train-for-object-detection-on-a-custom-dataset-step-by-step-guide-353363
- CVAT labelling tool: https://github.com/cvat-ai/cvat
- Label Studio: https://labelstud.io/
- ByteTrack paper: https://arxiv.org/abs/2110.06864
- BoT-SORT paper (tracking with appearance): https://arxiv.org/abs/2206.14651
- Person re-identification library (OSNet): https://github.com/KaiyangZhou/deep-person-reid
- TalkNet active speaker detection: https://github.com/TaoRuijie/TalkNet_ASD
- AutoOEP, a recent exam proctoring system (2025): https://arxiv.org/abs/2509.10887v2
- iExam (face detection and recognition in exams): https://arxiv.org/pdf/2206.13356v3
