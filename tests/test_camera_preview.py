import asyncio
import base64
import json
from types import SimpleNamespace

import numpy as np

from app.api import system
from app.config import get_settings
from app.vision.sources import CameraHub, ListFrameSource


def registered_camera(client, source):
    camera = client.post('/api/cameras', json={'name': 'Room camera', 'source': source})
    assert camera.status_code == 201
    room = client.post('/api/classrooms', json={'name': 'Preview room', 'camera_id': camera.json()['id']})
    assert room.status_code == 201
    return camera.json()['id'], room.json()['id']


def test_classroom_preview_loads_recovers_and_closes(client, monkeypatch):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    closed = []

    class RecoveringSource(ListFrameSource):
        @property
        def last_error(self):
            return 'Camera stopped delivering frames' if self._i == 1 else None

        def close(self):
            closed.append(True)

    def open_source(source, interval, *, consumer):
        assert source == 'dss://100$1$0$0'
        assert consumer == 'preview'
        return RecoveringSource([None, None, frame])

    _, room = registered_camera(client, 'dss://100$1$0$0')
    monkeypatch.setattr(system, 'get_hub', lambda: SimpleNamespace(open=open_source))
    monkeypatch.setattr(system, 'PREVIEW_INTERVAL_S', 0)
    path = f'/api/classrooms/{room}/preview'

    response = client.get(path)
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['content-type'] == 'application/x-ndjson'
    events = [json.loads(line) for line in response.iter_lines()]
    assert [event['status'] for event in events] == ['loading', 'offline', 'live', 'ended']
    assert base64.b64decode(events[2]['jpeg']).startswith(b'\xff\xd8')
    assert closed == [True]

    client.patch(f'/api/classrooms/{room}', json={'active': False})
    assert client.get(path).status_code == 409
    assert closed == [True]


def test_closing_preview_releases_camera_even_while_waiting_for_frames(monkeypatch):
    closed = []

    class IdleSource(ListFrameSource):
        def close(self):
            closed.append(True)

    monkeypatch.setattr(system, 'get_hub', lambda: SimpleNamespace(open=lambda *a, **kw: IdleSource([None, None])))

    async def connected():
        return False

    async def disconnect_during_preview():
        events = system._preview_frames(SimpleNamespace(is_disconnected=connected), 1, (2, 'dss://100$1$0$0'))
        assert json.loads(await anext(events))['status'] == 'loading'
        await events.aclose()

    asyncio.run(disconnect_during_preview())
    assert closed == [True]


def test_preview_ends_after_room_camera_changes(client, monkeypatch):
    closed = []

    class Source(ListFrameSource):
        def close(self):
            closed.append(True)

    _, room = registered_camera(client, 'dss://100$1$0$0')
    actual_lookup = system._classroom_camera
    assignments = iter([actual_lookup(room), None])
    monkeypatch.setattr(system, '_classroom_camera', lambda room: next(assignments))
    monkeypatch.setattr(system, 'get_hub', lambda: SimpleNamespace(open=lambda *a, **kw: Source([])))
    monkeypatch.setattr(system, 'PREVIEW_SCOPE_CHECK_S', 0)

    response = client.get(f'/api/classrooms/{room}/preview')
    assert response.status_code == 200
    assert response.json()['status'] == 'ended'
    assert closed == [True]


def test_preview_shares_capture_and_keeps_role_snapshots_scoped(client, monkeypatch):
    source = 'dss://100$1$0$0'
    camera, room = registered_camera(client, source)
    monkeypatch.setattr(get_settings(), 'teacher_key', 'teacher-preview-test')
    teacher = {'X-API-Key': 'teacher-preview-test'}
    assert client.get(f'/api/classrooms/{room}/preview', headers=teacher).status_code == 403
    assert client.get('/api/cameras', headers=teacher).status_code == 403
    assert client.get(f'/api/cameras/{camera}/health', headers=teacher).status_code == 403

    captures = []

    class Grabber:
        last_error = None

        def __init__(self, path):
            assert path == source
            self.stopped = False
            captures.append(self)

        def latest(self, max_age_s):
            return np.zeros((48, 64, 3), dtype=np.uint8)

        def stop(self):
            self.stopped = True

    hub = CameraHub()
    monkeypatch.setattr('app.vision.sources._Grabber', Grabber)
    monkeypatch.setattr(system, 'get_hub', lambda: hub)

    snapshot = f'/api/cameras/{camera}/snapshot.jpg'
    preview = hub.open(source, 0.5, consumer='preview')
    exam = hub.open(source, 2.0, consumer='exam')
    assert len(captures) == 1
    assert client.get(f'{snapshot}?agent=exam', headers=teacher).status_code == 403
    assert client.get(f'{snapshot}?agent=attendance', headers=teacher).status_code == 409
    assert client.get(snapshot, headers=teacher).status_code == 409

    attendance = hub.open(source, 1.0, consumer='attendance')
    preview.close()
    assert not captures[0].stopped
    assert client.get(f'{snapshot}?agent=attendance', headers=teacher).headers['content-type'] == 'image/jpeg'
    attendance.close()
    exam.close()
    assert len(captures) == 1 and captures[0].stopped


def test_exam_consumers_read_each_capture_once_without_limiting_preview(monkeypatch):
    from app.vision import sources

    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(sources, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(sources._Grabber, '_run', lambda self: None)
    hub = CameraHub()
    path = 'dss://100$1$0$0'
    exam = hub.open(path, 1.0, consumer='exam')
    other_exam = hub.open(path, 1.0, consumer='exam')
    preview = hub.open(path, 0.5, consumer='preview')
    try:
        grabber = hub._grabbers[path]
        clock.now = 100.5
        grabber._publish(np.zeros((48, 64, 3), dtype=np.uint8))
        assert exam.next_frame() is not None and other_exam.next_frame() is not None
        assert exam.next_frame() is None and other_exam.next_frame() is None
        assert preview.next_frame() is not None and preview.next_frame() is not None
        clock.now = 101.0
        assert exam.timestamp() == 0.5
        assert exam.generation == 1

        clock.now = 106.0
        assert preview.next_frame() is None
        grabber._publish(np.full((48, 64, 3), 15, dtype=np.uint8))
        assert exam.next_frame().mean() == 15
        assert exam.timestamp() == 6.0 and exam.generation == 2
    finally:
        exam.close()
        other_exam.close()
        preview.close()


def test_manual_rtsp_registration_and_probe_preserve_source_server_side(client, monkeypatch):
    source = 'rtsp://operator:stub-password@example.test:554/live?token=stub-token'
    camera, _ = registered_camera(client, source)
    listed = client.get('/api/cameras').json()[0]
    assert listed['source_masked'] == 'rtsp://operator:***@example.test:554/live'

    calls = []

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self):
            calls.append('release')

    def open_capture(url, *_):
        calls.append(url)
        return Capture()

    monkeypatch.setattr('app.vision.sources.cv2.VideoCapture', open_capture)
    response = client.get(f'/api/cameras/{camera}/health')
    assert response.status_code == 200
    assert response.json()['ok'] and response.json()['width'] == 64
    assert calls == [source, 'release']
