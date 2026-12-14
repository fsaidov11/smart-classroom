"""Register a camera and its classroom in one step (the server must be running).

Usage:
    python scripts/quick_setup.py --key ADMIN_KEY --room "Room 204" --camera "rtsp://admin:PASS@192.168.1.64:554/Streaming/Channels/101"
    python scripts/quick_setup.py --key ADMIN_KEY --room "My desk" --camera 0
    python scripts/quick_setup.py --key ADMIN_KEY --room "Demo" --camera "C:\\videos\\classroom.mp4"

Add --course CS301 --session "Week 9 lecture" to also create a class session for that course.
"""
import argparse
import sys

import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="administrator key (SC_API_KEY in .env)")
    ap.add_argument("--room", required=True)
    ap.add_argument("--camera", required=True, help="RTSP/HTTP address, webcam number, or video file")
    ap.add_argument("--course", help="course code, e.g. CS301 (must exist, e.g. from portal_import)")
    ap.add_argument("--session", help="title of a class session to create for that course")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    a = ap.parse_args()

    c = httpx.Client(base_url=a.server + "/api", headers={"X-API-Key": a.key}, timeout=30)
    try:
        c.get("/health").raise_for_status()
    except httpx.HTTPError:
        sys.exit(f"Server not reachable at {a.server}. Start it first: uvicorn app.main:app --port 8000")
    if c.get("/me").status_code != 200:
        sys.exit("The key was refused. Use the SC_API_KEY value from your .env file.")

    cams = {x["name"]: x for x in c.get("/cameras").json()}
    cam = cams.get(a.room) or c.post("/cameras", json={"name": a.room, "source": a.camera}).raise_for_status().json()
    print(f"Camera '{a.room}' (id {cam['id']}): {cam['source_masked']}")
    print("Testing the camera (up to 8 s) ...")
    h = c.get(f"/cameras/{cam['id']}/health").json()
    if h.get("ok"):
        print(f"  OK {h['width']}x{h['height']}" + (f"  - {h['note']}" if h.get("note") else ""))
    else:
        print(f"  NOT OK: {h.get('error')}. Check the address with: python scripts/check_camera.py \"{a.camera}\"")

    rooms = {x["name"]: x for x in c.get("/classrooms").json()}
    room = rooms.get(a.room) or c.post("/classrooms", json={"name": a.room, "camera_id": cam["id"]}).raise_for_status().json()
    print(f"Classroom '{room['name']}' (id {room['id']}) uses camera {room['camera_id']}")

    if a.course:
        course = next((x for x in c.get("/courses").json() if x["code"] == a.course), None)
        if course is None:
            sys.exit(f"Course {a.course} not found. Import students first: python -m app.attendance.portal_import Photos --course {a.course} --course-name \"...\"")
        s = c.post("/sessions", json={"course_id": course["id"], "classroom_id": room["id"],
                                      "title": a.session or "Test session"}).raise_for_status().json()
        print(f"Session #{s['id']} '{s['title']}' created for {a.course}")
    print(f"\nDone. Open {a.server} in your browser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
