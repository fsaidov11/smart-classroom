"""Dahua DSS V8.7 REST integration (manual sections 3.1, 3.3.2.1 and 3.4.1).

No credentials or streaming tokens are persisted or returned by diagnostic endpoints.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import re
import ssl
import threading
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from app.config import get_settings

AUTH = '/brms/api/v1.0/accounts/authorize'
KEEPALIVE = '/brms/api/v1.0/accounts/keepalive'
UPDATE = '/brms/api/v1.0/accounts/updateToken'
LOGOUT = '/brms/api/v1.0/accounts/unauthorize'
START = '/brms/api/v1.0/MTS/Video/StartVideo'
DEVICE_TREE = '/brms/api/v1.0/tree/devices'
DSS_SOURCE_PREFIX = 'dss://'
log = logging.getLogger(__name__)
_client_lock = threading.Lock()


class DSSError(RuntimeError):
    """A DSS failure with a message safe to show in diagnostics."""


class DSSConfigurationError(DSSError):
    pass


class DSSSessionExpired(DSSError):
    pass


class DSSStreamUnavailable(DSSError):
    pass


def dss_error_detail(error: Exception) -> str:
    if isinstance(error, DSSError):
        return str(error)
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        messages = {
            401: 'DSS rejected authentication',
            403: 'DSS rejected the endpoint or account access',
            404: 'DSS endpoint was not found',
        }
        return f'{messages.get(status, "DSS request failed")} (HTTP {status})'
    if isinstance(error, httpx.TimeoutException):
        return 'DSS request timed out'
    if isinstance(error, httpx.ConnectError):
        message = str(error).lower()
        if 'dss certificate fingerprint did not match' in message:
            return 'DSS TLS certificate fingerprint did not match the configured pin.'
        if 'certificate_verify_failed' in message:
            if 'unable to get local issuer certificate' in message or 'self-signed certificate' in message:
                return 'DSS TLS certificate verification failed. Configure the trusted PEM issuer chain in SC_DSS_CA_BUNDLE.'
            if 'hostname mismatch' in message or 'ip address mismatch' in message:
                return 'DSS TLS certificate verification failed. Set SC_DSS_BASE_URL to a hostname covered by the certificate.'
            return 'DSS TLS certificate verification failed. Check the server name and CA bundle.'
        return 'Could not connect to DSS. Check the configured address and network.'
    return 'DSS communication failed'


def channel_source(channel_id: str) -> str:
    if not channel_id or len(channel_id) > 128 or any(
        not ch.isprintable() or ch.isspace() or ch in '/\\:?@#|' for ch in channel_id
    ):
        raise ValueError('Invalid DSS channel ID')
    return DSS_SOURCE_PREFIX + channel_id


@lru_cache(maxsize=1)
def _configured_client() -> DSSClient:
    settings = get_settings()
    if not (settings.dss_base_url and settings.dss_username and settings.dss_password):
        raise DSSConfigurationError('Configure SC_DSS_BASE_URL, SC_DSS_USERNAME and SC_DSS_PASSWORD')
    try:
        return DSSClient(settings.dss_base_url, settings.dss_username, settings.dss_password,
                         verify_tls=settings.dss_verify_tls, ca_bundle=settings.dss_ca_bundle,
                         cert_sha256=settings.dss_cert_sha256)
    except (ValueError, OSError) as e:
        raise DSSConfigurationError('Check the configured DSS URL and CA bundle') from e


def get_dss_client() -> DSSClient:
    with _client_lock:
        return _configured_client()


def close_dss_client() -> None:
    with _client_lock:
        if not _configured_client.cache_info().currsize:
            return
        client = _configured_client()
        try:
            client.logout()
        except (DSSError, httpx.HTTPError) as e:
            log.warning('DSS logout failed: %s', dss_error_detail(e))
        finally:
            client.close()
            _configured_client.cache_clear()


def signature(username: str, password: str, realm: str, random_key: str) -> str:
    md5 = lambda s: hashlib.md5(s.encode('utf-8')).hexdigest()
    return md5(md5(username + ':' + realm + ':' + md5(md5(username + md5(password)))) + ':' + random_key)


def append_stream_token(url: str, token: str) -> str:
    """Append DSS stream token, preserving other URL query parameters."""
    if not url.lower().startswith(('rtsp://', 'rtsps://')):
        raise ValueError('DSS returned a non-RTSP stream URL')
    p = urlsplit(url)
    if not p.hostname:
        raise ValueError('DSS returned an RTSP address without a host')
    if p.port == 0:
        raise ValueError('DSS returned an invalid RTSP stream port')
    if not token:
        return url
    query = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k != 'token']
    query.append(('token', token))
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(query), p.fragment))


def override_media_address(url: str, host: str = '', port: int | None = None) -> str:
    """Replace the advertised RTSP destination when DSS returns an unreachable address."""
    p = urlsplit(url)
    if p.scheme.lower() not in ('rtsp', 'rtsps') or not p.hostname:
        raise ValueError('DSS returned an invalid RTSP stream URL')
    try:
        original_port = p.port
    except ValueError as e:
        raise ValueError('DSS returned an invalid RTSP stream port') from e
    host = host.strip()
    if not host and port is None:
        return url
    if host:
        host = host.strip('[]')
        if not host or any(ch.isspace() or ch in '/?#@' for ch in host):
            raise ValueError('DSS media host must be a hostname or IP address')
        if ':' in host:
            try:
                ipaddress.IPv6Address(host)
            except ValueError as e:
                raise ValueError('DSS media host must be a hostname or IP address') from e
        authority_host = f'[{host}]' if ':' in host else host
        user_info = ''
    else:
        authority_host = p.hostname
        user_info = p.netloc.rsplit('@', 1)[0] + '@' if '@' in p.netloc else ''
        if ':' in p.hostname:
            authority_host = f'[{p.hostname}]'
    media_port = port if port is not None else original_port
    authority = f'{user_info}{authority_host}'
    if media_port is not None:
        if not 1 <= media_port <= 65535:
            raise ValueError('DSS media port must be between 1 and 65535')
        authority += f':{media_port}'
    return urlunsplit((p.scheme, authority, p.path, p.query, p.fragment))


def _pinned_dss_tls(cert_sha256: str) -> ssl.SSLContext:
    fingerprint = cert_sha256.strip().replace(':', '').lower()
    if not re.fullmatch(r'[0-9a-f]{64}', fingerprint):
        raise DSSConfigurationError('SC_DSS_CERT_SHA256 must contain the trusted certificate’s SHA-256 fingerprint.')

    class PinnedSocket(ssl.SSLSocket):
        def do_handshake(self, block: bool = False) -> None:
            super().do_handshake(block)
            certificate = self.getpeercert(binary_form=True)
            if not certificate or not hmac.compare_digest(hashlib.sha256(certificate).hexdigest(), fingerprint):
                self.close()
                raise ssl.SSLCertVerificationError('DSS certificate fingerprint did not match')

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    # The configured SHA-256 pin authenticates the peer before HTTP sends any credentials.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.sslsocket_class = PinnedSocket
    return context


class DSSClient:
    def __init__(self, base_url: str, username: str, password: str, *, verify_tls: bool = True,
                 ca_bundle: Path | None = None, cert_sha256: str = '',
                 transport: httpx.BaseTransport | None = None):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ('https', 'http') or not parsed.hostname:
            raise ValueError('DSS URL must be an absolute HTTP(S) address')
        if parsed.username or parsed.password or parsed.path not in ('', '/') or parsed.query:
            raise ValueError('DSS URL must contain only scheme, hostname and optional port')
        self.base_url = base_url.rstrip('/')
        self.username = username
        self._password = password
        verify: bool | ssl.SSLContext = verify_tls
        if cert_sha256:
            if parsed.scheme != 'https' or not verify_tls or ca_bundle:
                raise DSSConfigurationError('Use SC_DSS_CERT_SHA256 with verified HTTPS and no separate CA bundle.')
            verify = _pinned_dss_tls(cert_sha256)
        elif verify_tls and ca_bundle:
            verify = ssl.create_default_context()
            verify.load_verify_locations(cafile=str(ca_bundle))
        self._http = httpx.Client(base_url=self.base_url, verify=verify, timeout=8.0,
                                  transport=transport, follow_redirects=False, trust_env=not bool(cert_sha256))
        self._token = None
        self._expires = 0.0
        self._refresh_at = 0.0
        self._lock = threading.RLock()

    def close(self):
        self._http.close()

    def logout(self) -> None:
        with self._lock:
            if not self._token:
                return
            try:
                self._request('POST', LOGOUT)
            except DSSSessionExpired:
                pass  # DSS has already invalidated this session.
            finally:
                self._token = None

    def _request(self, method, path, *, body=None, auth=True):
        headers = {'Accept-Language': 'en', 'Content-Type': 'application/json;charset=UTF-8'}
        if auth:
            if not self._token:
                raise DSSError('DSS is not authenticated')
            headers['X-Subject-Token'] = self._token
        r = self._http.request(method, path, json=body if body is not None else {}, headers=headers)
        if auth and r.status_code == 401:
            raise DSSSessionExpired('DSS rejected the session token (HTTP 401)')
        r.raise_for_status()
        result = self._response_object(r)
        code = str(result.get('code', 1000))
        if auth and code == '7000':
            raise DSSSessionExpired('DSS rejected the session token (code 7000)')
        if code == '1103':
            raise DSSError('DSS denied permission for this operation (code 1103)')
        if code != '1000':
            if code.isascii() and code.isdecimal() and len(code) <= 9:
                raise DSSError(f'DSS returned error code {code}')
            raise DSSError('DSS returned an invalid error code')
        return result.get('data', result)

    @staticmethod
    def _response_object(response):
        try:
            result = response.json()
        except ValueError as e:
            raise DSSError('DSS returned a non-JSON response') from e
        if not isinstance(result, dict):
            raise DSSError('DSS returned an unexpected response format')
        return result

    @staticmethod
    def _seconds(data: dict, field: str, default: int) -> int:
        try:
            return max(1, int(data.get(field) or default))
        except (ValueError, TypeError, OverflowError) as e:
            raise DSSError('DSS returned invalid session timing') from e

    def login(self):
        with self._lock:
            # The first 401 response is expected per DSS manual §3.1.1.
            r = self._http.post(AUTH, json={'userName': self.username, 'ipAddress': '', 'clientType': 'WINPC_V2'})
            if r.status_code not in (200, 401):
                r.raise_for_status()
                raise DSSError('Unexpected DSS challenge response')
            challenge = self._response_object(r)
            if not challenge.get('realm') or not challenge.get('randomKey'):
                raise DSSError('DSS challenge lacks realm/randomKey')
            payload = {'mac': '02-00-00-00-00-00', 'deviceSN': '',
                       'signature': signature(self.username, self._password, challenge['realm'], challenge['randomKey']),
                       'userName': self.username, 'randomKey': challenge['randomKey'], 'publicKey': '',
                       'ipAddress': '', 'clientType': 'WINPC_V2', 'userType': '0',
                       'secretKey': '', 'secretVector': '', 'loginType': '1'}
            result = self._request('POST', AUTH, body=payload, auth=False)
            if not isinstance(result, dict) or not result.get('token'):
                raise DSSError('DSS login response has no token')
            duration = self._seconds(result, 'duration', 30)
            token_rate = self._seconds(result, 'tokenRate', 1800)
            self._token = result['token']
            now = time.monotonic()
            self._expires = now + duration * .7
            self._refresh_at = now + token_rate * .7
            return {'authenticated': True, 'keepalive_seconds': duration}

    def _ensure(self):
        with self._lock:
            now = time.monotonic()
            if not self._token:
                self.login()
                return
            try:
                if now >= self._refresh_at:
                    result = self._request('POST', UPDATE) or {}
                    if not isinstance(result, dict):
                        raise DSSError('DSS returned an unexpected token update response')
                    duration = self._seconds(result, 'duration', 30)
                    token_rate = self._seconds(result, 'tokenRate', 1800)
                    self._token = result.get('token') or self._token
                    self._refresh_at = now + token_rate * .7
                    self._expires = now + duration * .7
                elif now >= self._expires:
                    result = self._request('PUT', KEEPALIVE, body={'token': self._token}) or {}
                    if not isinstance(result, dict):
                        raise DSSError('DSS returned an unexpected keepalive response')
                    duration = self._seconds(result, 'duration', 30)
                    self._token = result.get('token') or self._token
                    self._expires = now + duration * .7
            except DSSSessionExpired:
                log.info('DSS rejected the session during renewal. Signing in again.')
                self._token = None
                self.login()

    def _session_request(self, method, path, *, body):
        with self._lock:
            self._ensure()
            try:
                return self._request(method, path, body=body)
            except DSSSessionExpired:
                log.info('DSS rejected the session during a resource request. Signing in again.')
                self._token = None
                self.login()
                try:
                    return self._request(method, path, body=body)
                except DSSSessionExpired:
                    self._token = None
                    raise

    def start_video(self, channel_id: str, stream_type: int = 2) -> str:
        return self.video_addresses(channel_id, stream_type)[0]

    def video_addresses(self, channel_id: str, stream_type: int = 2) -> list[str]:
        channel_source(channel_id)
        if stream_type not in (1, 2):
            raise ValueError('stream_type must be 1 or 2')
        data = self._session_request('POST', START, body={'data': {'streamType': str(stream_type),
            'trackId': '', 'channelId': channel_id, 'keyCode': '', 'dataType': '1',
            'enableRtsps': '0', 'enableMulticast': '0', 'fakeSdp': '0'}})
        if not isinstance(data, dict):
            raise DSSError('DSS returned an unexpected StartVideo response')
        addresses = []
        token = str(data.get('token') or '')
        for field in ('url', 'url2'):
            url = data.get(field)
            if isinstance(url, str):
                for candidate in filter(None, map(str.strip, url.split('|'))):
                    try:
                        addresses.append(append_stream_token(candidate, token))
                    except ValueError:
                        log.warning('DSS StartVideo advertised an invalid RTSP address')
        if not addresses:
            raise DSSError('DSS returned no usable RTSP address')
        return list(dict.fromkeys(addresses))

    def device_tree(self):
        """Request the DSS device tree with area permissions and video filtering."""
        return self._session_request('POST', DEVICE_TREE, body={
            'deviceCodes': [], 'categories': [], 'containVirtualDevice': '1',
            'sourceTypes': [], 'resourceTypes': ['1'], 'filterAreaAuthority': '1',
        })

    def channels(self):
        """Read authorized video channels from devices, units and their channels."""
        tree = self.device_tree()
        if not isinstance(tree, (dict, list)):
            raise DSSError('DSS returned an unexpected device tree format')
        branches = ('devices', 'units', 'channels', 'children', 'orgs', 'results')
        if isinstance(tree, dict) and not any(isinstance(tree.get(key), (dict, list)) for key in branches):
            raise DSSError('DSS returned a device tree without a device or channel collection')
        channels: dict[str, dict] = {}

        def walk(node, device_code=None, depth=0):
            if depth > 30:
                return
            if isinstance(node, list):
                for child in node:
                    walk(child, device_code, depth + 1)
            elif isinstance(node, dict):
                if node.get('authority') in ('0', 0):
                    return
                device_code = node.get('deviceCode') or device_code
                resource_type = node.get('resourceType')
                ident = node.get('channelId') or node.get('channelCode')
                if ident is None and resource_type in ('1', 1):
                    ident = node.get('code')
                if isinstance(ident, (str, int)) and resource_type in (None, '1', 1):
                    ident = str(ident)
                    try:
                        channel_source(ident)
                    except ValueError:
                        log.warning('DSS device tree returned an invalid channel ID')
                    else:
                        name = str(node.get('channelName') or node.get('name') or 'Unnamed channel')[:150]
                        status = str(node.get('status'))
                        channels.setdefault(ident, {
                            'channel_id': ident, 'name': name, 'channel_name': name,
                            'device_code': str(device_code) if device_code is not None else None,
                            'online': {'1': True, '0': False}.get(status),
                        })
                for key in branches:
                    if key in node:
                        walk(node[key], device_code, depth + 1)

        walk(tree)
        return {'channels': list(channels.values()), 'count': len(channels),
                'note': 'No authorized video channels returned by DSS.' if not channels else
                        'Only authorized video channels returned by DSS are listed.'}

    def status(self):
        with self._lock:
            self._ensure()
            return {'connected': True, 'server': self.base_url, 'authenticated': bool(self._token)}
