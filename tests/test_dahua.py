import hashlib
import json
import shutil
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import httpx
import pytest
from app.dahua import (AUTH, DEVICE_TREE, KEEPALIVE, LOGOUT, START, UPDATE, DSSClient,
                       append_stream_token, override_media_address, signature)

def test_signature_manual_formula():
    md5=lambda s: hashlib.md5(s.encode()).hexdigest()
    u,p,r,k='test','secret','realm','nonce'
    expected=md5(md5(u+':'+r+':'+md5(md5(u+md5(p))))+':'+k)
    assert signature(u,p,r,k)==expected

def test_stream_token():
    assert append_stream_token('rtsp://server/live?x=1','abc')=='rtsp://server/live?x=1&token=abc'
    assert append_stream_token('rtsp://server/live?x=1&x=2&token=old', 'new') == 'rtsp://server/live?x=1&x=2&token=new'


@pytest.mark.skipif(shutil.which('openssl') is None, reason='OpenSSL is needed to generate a fixture certificate')
def test_configured_dss_pin_rejects_a_different_peer_before_sending_login(tmp_path):
    from app.dahua import dss_error_detail

    cert = tmp_path / 'dss.pem'
    key = tmp_path / 'key.pem'
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
                    '-subj', '/CN=dss-fixture', '-out', str(cert), '-keyout', str(key)],
                   capture_output=True, check=True, timeout=10)
    fingerprint = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
    calls = []

    class DSSHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if 'signature' in body:
                self.send_response(200)
                response = {'token': 'fixture-token'}
            else:
                self.send_response(401)
                response = {'realm': 'r', 'randomKey': 'k'}
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    with HTTPServer(('127.0.0.1', 0), DSSHandler) as server:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(cert, key)
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f'https://127.0.0.1:{server.server_port}'
        wrong_pin = DSSClient(url, 'fixture', 'fixture', cert_sha256='0' * 64)
        correct_pin = DSSClient(url, 'fixture', 'fixture', cert_sha256=fingerprint)
        try:
            with pytest.raises(httpx.ConnectError) as error:
                wrong_pin.status()
            assert 'fingerprint did not match' in dss_error_detail(error.value)
            assert calls == []
            assert correct_pin.status()['authenticated']
            assert calls == [AUTH, AUTH]
        finally:
            wrong_pin.close()
            correct_pin.close()
            server.shutdown()
            worker.join(timeout=5)


@pytest.mark.parametrize(('requested_type', 'expected_types', 'succeeds'), [
    (None, [1, 2], True),
    (1, [1], False),
    (2, [2], True),
])
def test_probe_can_fall_back_to_substream_without_changing_an_explicit_profile(monkeypatch, requested_type, expected_types, succeeds):
    import numpy as np
    from app.config import get_settings
    from app.vision.sources import probe_source

    attempts = []
    released = []

    class DSS:
        def video_addresses(self, channel_id, stream_type):
            assert channel_id == '100$1$0$0'
            attempts.append(stream_type)
            return [f'rtsp://fixture/live/{stream_type}?token=fresh-{stream_type}']

    class Capture:
        def __init__(self, url, *_):
            self.usable = url.endswith('token=fresh-2')

        def isOpened(self):
            return True

        def read(self):
            return (True, np.zeros((48, 64, 3), dtype=np.uint8)) if self.usable else (False, None)

        def release(self):
            released.append(self.usable)

    monkeypatch.setattr(get_settings(), 'dss_stream_type', 1)
    monkeypatch.setattr(get_settings(), 'dss_media_host', '')
    monkeypatch.setattr(get_settings(), 'dss_media_port', None)
    monkeypatch.setattr('app.vision.sources.get_dss_client', DSS)
    monkeypatch.setattr('app.vision.sources.cv2.VideoCapture', Capture)
    result = probe_source('dss://100$1$0$0', stream_type=requested_type)
    assert attempts == expected_types
    assert released == [stream_type == 2 for stream_type in expected_types]
    assert result['ok'] is succeeds
    if succeeds:
        assert (result['width'], result['height']) == (64, 48)

def test_override_media_address_preserves_stream_query():
    assert override_media_address('rtsp://internal/live?stream=1&token=abc', '203.0.113.10', 9100) == \
        'rtsp://203.0.113.10:9100/live?stream=1&token=abc'
    assert override_media_address('rtsp://internal:8554/live?token=abc', port=9100) == \
        'rtsp://internal:9100/live?token=abc'
    assert override_media_address('rtsp://user:pass@internal/live', port=9100) == \
        'rtsp://user:pass@internal:9100/live'

def test_auth_and_video():
    calls=[]
    def handler(req):
        calls.append((req.url.path,req.headers.get('X-Subject-Token')))
        if len(calls)==1:
            return httpx.Response(401,json={'realm':'realm','randomKey':'nonce'})
        if len(calls)==2:
            return httpx.Response(200,json={'token':'t123','duration':30,'tokenRate':1800})
        assert req.headers['X-Subject-Token']=='t123'
        assert req.url.path == START and req.method == 'POST'
        assert json.loads(req.content)['data'] == {
            'streamType': '1', 'trackId': '', 'channelId': '123$1$0$0', 'keyCode': '',
            'dataType': '1', 'enableRtsps': '0', 'enableMulticast': '0', 'fakeSdp': '0',
        }
        return httpx.Response(200,json={'code':1000,'data':{'url':'rtsp://camera/live','token':'stream123'}})
    c=DSSClient('https://dss.example', 'user','pass',transport=httpx.MockTransport(handler))
    assert c.start_video('123$1$0$0', 1)=='rtsp://camera/live?token=stream123'
    assert len(calls)==3
    c.close()


def test_logout_releases_only_the_existing_dss_session():
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if len(calls) == 1:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if len(calls) == 2:
            return httpx.Response(200, json={'token': 'app-session'})
        assert req.url.path == LOGOUT and req.method == 'POST'
        assert req.headers['X-Subject-Token'] == 'app-session'
        assert json.loads(req.content) == {}
        return httpx.Response(200, json={'code': 1000, 'data': None})

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    try:
        c.logout()
        c.login()
        c.logout()
        c.logout()
        assert calls == [AUTH, AUTH, LOGOUT]
    finally:
        c.close()

def test_authorized_device_tree_discovery():
    calls = []
    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if len(calls) == 2:
            return httpx.Response(200, json={'token': 't', 'duration': 30, 'tokenRate': 1800})
        assert req.method == 'POST'
        assert req.url.path == '/brms/api/v1.0/tree/devices'
        assert req.headers['X-Subject-Token'] == 't'
        assert b'"filterAreaAuthority":"1"' in req.content and b'"resourceTypes":["1"]' in req.content
        return httpx.Response(200, json={'code': 1000, 'data': {'devices': [
            {'deviceCode': '100', 'units': [{'channels': [
                {'channelCode': '100$1$0$0', 'channelName': 'Camera A', 'status': '1'},
                {'channelCode': '100$1$0$1', 'channelName': 'Access control', 'resourceType': '2'},
                {'channelCode': '100$1$0$2', 'authority': '0'},
            ]}]},
            {'name': 'Room B', 'channels': [{'channelId': '100$2$0$0', 'name': 'Camera B', 'status': 0}]},
        ]}})
    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    result = c.channels()
    assert result['count'] == 2
    assert result['channels'] == [
        {'channel_id': '100$1$0$0', 'name': 'Camera A', 'channel_name': 'Camera A', 'device_code': '100', 'online': True},
        {'channel_id': '100$2$0$0', 'name': 'Camera B', 'channel_name': 'Camera B', 'device_code': None, 'online': False},
    ]
    c.close()


@pytest.mark.parametrize('rejection', [401, 7000])
def test_discovery_recovers_from_expired_keepalive(monkeypatch, rejection):
    now = 0
    monkeypatch.setattr('app.dahua.time.monotonic', lambda: now)
    token_number = 0
    calls = []

    def handler(req):
        nonlocal token_number
        calls.append(req.url.path)
        if req.url.path == AUTH and b'signature' not in req.content:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if req.url.path == AUTH:
            token_number += 1
            return httpx.Response(200, json={'token': f't{token_number}', 'duration': 30})
        if req.url.path == KEEPALIVE:
            assert req.headers['X-Subject-Token'] == 't1' and b'"token":"t1"' in req.content
            return httpx.Response(401) if rejection == 401 else httpx.Response(200, json={'code': 7000})
        assert req.url.path == DEVICE_TREE
        assert req.headers['X-Subject-Token'] == 't2'
        return httpx.Response(200, json={'code': 1000, 'data': {'devices': [
            {'channels': [{'channelCode': '100$1$0$0', 'channelName': 'Camera A'}]},
            {'authority': '0', 'channels': [{'channelCode': '100$2$0$0'}]},
        ]}})

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    try:
        assert c.status()['authenticated']
        now = 90
        result = c.channels()
        assert result['count'] == 1
        assert result['channels'][0]['name'] == 'Camera A'
        assert result['channels'][0]['online'] is None
        assert calls == [AUTH, AUTH, KEEPALIVE, AUTH, AUTH, DEVICE_TREE]
    finally:
        c.close()


@pytest.mark.parametrize(('status', 'detail'), [
    (200, 'DSS denied permission for this operation (code 1103)'),
    (403, 'DSS rejected the endpoint or account access (HTTP 403)'),
])
def test_discovery_keeps_permission_failure_out_of_login_retry(client, monkeypatch, caplog, status, detail):
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if len(calls) == 1:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if len(calls) == 2:
            return httpx.Response(200, json={'token': 'private-session-value'})
        return httpx.Response(status, json={'code': 1103, 'desc': 'private upstream payload'})

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    monkeypatch.setattr('app.api.dahua.get_dss_client', lambda: c)
    try:
        result = client.get('/api/dahua/channels')
        assert result.status_code == 502
        assert result.json() == {'detail': detail}
        assert calls == [AUTH, AUTH, DEVICE_TREE]
        assert 'channel discovery failed' in caplog.text
        assert 'private upstream payload' not in caplog.text and 'private-session-value' not in caplog.text
    finally:
        c.close()


@pytest.mark.parametrize(('elapsed', 'renewal_path', 'method'), [(24, KEEPALIVE, 'PUT'), (1261, UPDATE, 'POST')])
def test_token_renewal_and_empty_authorized_tree(monkeypatch, elapsed, renewal_path, method):
    now = 0
    monkeypatch.setattr('app.dahua.time.monotonic', lambda: now)
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path == AUTH and b'signature' not in req.content:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if req.url.path == AUTH:
            return httpx.Response(200, json={'token': 'before-renewal', 'duration': 30, 'tokenRate': 1800})
        if req.url.path == renewal_path:
            assert req.method == method
            assert req.headers['X-Subject-Token'] == 'before-renewal'
            return httpx.Response(200, json={'code': '1000', 'data': {'token': 'after-renewal'}})
        assert req.url.path == DEVICE_TREE and req.headers['X-Subject-Token'] == 'after-renewal'
        return httpx.Response(200, json={'code': 1000, 'data': {'devices': []}})

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    try:
        c.login()
        now = elapsed
        assert c.channels() == {'channels': [], 'count': 0, 'note': 'No authorized video channels returned by DSS.'}
        assert calls == [AUTH, AUTH, renewal_path, DEVICE_TREE]
    finally:
        c.close()


@pytest.mark.parametrize(('request_error', 'expected'), [
    (httpx.ConnectError('connection refused: private detail'), 'Could not connect to DSS.'),
    (httpx.ConnectError('[SSL: CERTIFICATE_VERIFY_FAILED] private detail'), 'DSS TLS certificate verification failed.'),
    (httpx.ConnectError('[SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate: private detail'),
     'DSS TLS certificate verification failed. Configure the trusted PEM issuer chain in SC_DSS_CA_BUNDLE.'),
    (httpx.ConnectError('[SSL: CERTIFICATE_VERIFY_FAILED] IP address mismatch: private detail'),
     'DSS TLS certificate verification failed. Set SC_DSS_BASE_URL to a hostname covered by the certificate.'),
    (httpx.ReadTimeout('timeout with private detail'), 'DSS request timed out'),
])
def test_discovery_transport_errors_are_actionable_and_safe(client, monkeypatch, caplog, request_error, expected):
    def handler(req):
        raise request_error

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    monkeypatch.setattr('app.api.dahua.get_dss_client', lambda: c)
    try:
        response = client.get('/api/dahua/channels')
        assert response.status_code == 502 and response.json()['detail'].startswith(expected)
        assert 'private detail' not in response.text and 'private detail' not in caplog.text
    finally:
        c.close()


def test_discovery_rejects_unrecognized_success_payload(client, monkeypatch):
    def handler(req):
        if req.url.path == AUTH and b'signature' not in req.content:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if req.url.path == AUTH:
            return httpx.Response(200, json={'token': 't'})
        return httpx.Response(200, json={'code': 1000, 'data': {'unexpected': []}})

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    monkeypatch.setattr('app.api.dahua.get_dss_client', lambda: c)
    try:
        response = client.get('/api/dahua/channels')
        assert response.status_code == 502
        assert 'without a device or channel collection' in response.json()['detail']
    finally:
        c.close()


def test_registered_dss_camera_retries_rtsp_addresses_with_fresh_tokens(client, monkeypatch):
    import numpy as np

    start_count = 0

    def handler(req):
        nonlocal start_count
        if req.url.path == AUTH and b'signature' not in req.content:
            return httpx.Response(401, json={'realm': 'r', 'randomKey': 'k'})
        if req.url.path == AUTH:
            return httpx.Response(200, json={'token': 't'})
        assert req.url.path == START
        assert b'100$1$0$0' in req.content
        assert b'"streamType":"1"' in req.content
        start_count += 1
        return httpx.Response(200, json={'code': 1000, 'data': {
            'url': 'rtsp://unreachable/live|rtsp://unreachable/live',
            'url2': 'rtsp://reachable/live?stream=2',
            'token': f'once-{start_count}',
        }})

    class Capture:
        def __init__(self, decodable):
            self.decodable = decodable
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            if self.decodable:
                return True, np.zeros((576, 704, 3), dtype=np.uint8)
            return False, None

        def release(self):
            self.released = True

    captures = []

    def open_capture(url, *_):
        cap = Capture(len(captures) == 1)
        captures.append((url, cap))
        return cap

    c = DSSClient('https://dss.example', 'u', 'p', transport=httpx.MockTransport(handler))
    monkeypatch.setattr('app.vision.sources.get_dss_client', lambda: c)
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), 'dss_media_host', 'media.example')
    monkeypatch.setattr(get_settings(), 'dss_media_port', 9100)
    monkeypatch.setattr('app.vision.sources.cv2.VideoCapture', open_capture)
    try:
        created = client.post('/api/cameras', json={'name': 'DSS Camera', 'source': 'dss://100$1$0$0'})
        assert created.status_code == 201
        camera = created.json()
        assert camera['source_masked'] == 'dss://100$1$0$0'
        health = client.get(f"/api/cameras/{camera['id']}/health")
        assert health.status_code == 200
        assert health.json()['ok'] and health.json()['width'] == 704
        assert 'once-' not in health.text
        assert [url for url, _ in captures] == [
            'rtsp://media.example:9100/live?token=once-1',
            'rtsp://media.example:9100/live?stream=2&token=once-2',
        ]
        assert all(cap.released for _, cap in captures)
    finally:
        c.close()
