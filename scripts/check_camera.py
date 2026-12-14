"""Check a camera BEFORE using it: connection, resolution, face sizes, people detected.

Works with an IP camera (RTSP/HTTP), a webcam ("0") or a video file. Saves a picture with
boxes so you can see what the models see. Does not need the server to be running.

Usage:
    python scripts/check_camera.py "rtsp://admin:PASSWORD@192.168.1.64:554/Streaming/Channels/101"
    python scripts/check_camera.py 0                      (laptop webcam)
    python scripts/check_camera.py "http://192.168.1.50:8080/video"   (phone with "IP Webcam" app)
"""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.vision.sources import _open_capture, mask_source  # noqa: E402


def grab(source: str, timeout_s: float = 10.0):
    cap = _open_capture(source)
    if not cap.isOpened():
        return None
    t0 = time.monotonic()
    frame = None
    while time.monotonic() - t0 < timeout_s:
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            if source.strip().isdigit() and time.monotonic() - t0 < 1.5:
                continue  # webcams need a moment to set exposure
            break
    cap.release()
    return frame


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    source = sys.argv[1]
    print(f"1. Connecting to {mask_source(source)} ...")
    frame = grab(source)
    if frame is None:
        print("   FAILED: no picture. Check the address, user name, password, and that this PC can reach the")
        print("   camera (same network; try opening the same address in VLC: Media > Open Network Stream).")
        return 2
    h, w = frame.shape[:2]
    print(f"   OK: {w}x{h}" + ("   (below 1280x720: faces further back may be too small)" if w < 1280 else ""))

    print("2. Looking for faces (first run downloads the face model, ~280 MB) ...")
    from app.config import get_settings
    from app.vision.engine import get_face_engine

    s = get_settings()
    faces = get_face_engine().detect(frame, embed=False, pose=True)
    big = [f for f in faces if f.width >= s.min_face_px]
    print(f"   {len(faces)} face(s) found; {len(big)} big enough for attendance (>= {s.min_face_px} px wide)")
    for f in sorted(faces, key=lambda f: f.bbox[0]):
        p = f"  head pitch {f.pose[0]:.0f}, yaw {f.pose[1]:.0f}" if f.pose else ""
        print(f"     face at x={f.bbox[0]:4d}: {f.width:3d} px wide" + ("" if f.width >= s.min_face_px else "  <- too small") + p)

    print("3. Looking for people and phones (first run downloads YOLOX-s, ~36 MB) ...")
    from app.vision.detector import YoloxDetector, ensure_model

    dets = YoloxDetector(ensure_model(s.model_dir, s.yolox_model)).detect(frame)
    # the detector keeps low-score people (0.25+) for the tracker; count only confident ones here
    people = [d for d in dets if d.label == "person" and d.score >= 0.4]
    phones = [d for d in dets if d.label == "cell_phone"]
    print(f"   {len(people)} person(s), {len(phones)} phone(s)")

    out = Path("camera_check.jpg")
    img = frame.copy()
    for d in people:
        cv2.rectangle(img, tuple(map(int, d.box[:2])), tuple(map(int, d.box[2:])), (170, 170, 170), 2)
    for d in phones:
        cv2.rectangle(img, tuple(map(int, d.box[:2])), tuple(map(int, d.box[2:])), (60, 60, 220), 3)
    for f in faces:
        c = (80, 175, 76) if f.width >= s.min_face_px else (0, 190, 255)
        cv2.rectangle(img, f.bbox[:2], f.bbox[2:], c, 2)
        cv2.putText(img, f"{f.width}px", (f.bbox[0], f.bbox[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    cv2.imwrite(str(out), img)
    print(f"\nSaved {out.resolve()}  (green = face OK, orange = too small, grey = person, red = phone)")
    if faces and not big:
        print("Tip: faces are too small. Move/zoom the camera closer, or use the camera's main 1080p stream.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
