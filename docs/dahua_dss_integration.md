# Dahua DSS V8.7 integration

## Repository and diagnosis

Smart Classroom runs a FastAPI backend and serves a single HTML and JavaScript dashboard. SQLAlchemy stores cameras, classroom assignments, student enrollment, and analysis sessions in SQLite by default. Configuration comes from `SC_` environment variables or `.env`. `X-API-Key` identifies an administrator, teacher, or exam supervisor. Each role key is shared across classrooms.

Attendance uses face embeddings and a review workflow. Classroom activity reports observations such as visible phones and raised hands. Exam invigilation produces alerts for supervisors to review. Sleep and yawning classification, board OCR, lecture summaries, and quiz generation are future capabilities.

Discovery follows `GET /api/dahua/channels` → the shared `DSSClient` → `POST /brms/api/v1.0/tree/devices` → the normalized channel list. The tree call sends `X-Subject-Token`, `resourceTypes=["1"]` for video, and `filterAreaAuthority="1"` for area permission filtering. DSS V8.7 §3.3.2.1 returns the device tree in one response. The separate device inventory in §3.3.1.2 is paginated and requires administrator privileges.

In the original live test, a fresh DSS login retrieved four channels through this endpoint. After an idle period, DSS answered the keepalive with HTTP 401. The old client retained the rejected token and the API returned its generic 502. A separate stream test showed that DSS advertised three RTSP addresses separated by `|`. One working address returned a 704×576 frame. Passing the combined string to the decoder failed.

The university certificate could not be verified by the local CA stores, and the configured IP is absent from its subject alternative names. The working attendance app had a saved certificate fingerprint for the same DSS endpoint. Smart Classroom now uses that exact pin and the same media destination. Verified live checks returned four authorized channels and decoded video from the assigned classroom camera.

The vendor reference is the supplied *Dahua DSS Platform API Document V8.7*, especially §§3.1.1–3.1.5, 3.3.2.1, 3.4.1, 5.3.1, 6.2, and 7.1.2. The supplied Postman collection covers visitor appointment and QR pass operations. Its credential fields and request scripts were treated as reference data. Camera diagnostics use the application's existing DSS settings.

## Implementation and verification

| Files | Behavior | Verification |
| --- | --- | --- |
| `app/dahua.py`, `app/api/dahua.py` | Reuse challenge authentication and scheduled token renewal. Reauthenticate on HTTP 401 or DSS code `7000` and retry the rejected request once. Decode `devices → units → channels`, retain the `name` field, add `channel_name`, `device_code`, and nullable `online`, and skip explicitly denied resources. A valid empty tree returns HTTP 200 with `count: 0`. Errors include a safe reason and operation in server logs. | `tests/test_dahua.py` covers token exchange, renewal, expiry, nested and older flat trees, empty results, permission errors, malformed responses, and network and TLS errors. |
| `app/dahua.py`, `app/vision/sources.py`, `app/main.py` | Request video with authenticated `POST /brms/api/v1.0/MTS/Video/StartVideo`. Try the configured stream profile first, then the alternate if decoding fails on every advertised address. An explicit `stream_type` in a probe tests that profile alone. Use a fresh single-use token for each capture attempt. | The DSS probe and registered-camera tests cover the request body, token handling, address and profile fallback, and released captures. |
| `app/api/admin.py`, `app/models.py`, `app/static/index.html` | Camera management is administrator-only. The existing `Camera.source` stores a stable `dss://channel-id` reference or the original manual source. DSS selection shows availability and offers **Test channel** before saving. The **Camera** field on a classroom row saves its assignment. | Tests post both source types and verify the masked response and capture path. The browser check selects, tests, saves, and assigns a mocked DSS channel. |
| `app/api/system.py`, `app/vision/sources.py`, `app/main.py`, `app/static/index.html` | A classroom preview shares the existing camera grabber with the agents. The browser reads JPEG frames through an authenticated HTTP stream at up to two frames per second, with no audio. Closing the preview releases its handle. Agent snapshots require an active classroom assignment and an eligible agent consumer. Preview images are held in memory and cleared from the dashboard when stopped. | `tests/test_camera_preview.py` covers assignment and role checks, loading, offline recovery, one shared capture, frame delivery, and cleanup. The browser check renders a synthetic frame and verifies cleanup on Stop and navigation. |
| `app/config.py`, `app/dahua.py`, `.env.example`, `docs/START_HERE_UBUNTU.md` | HTTPS peer verification defaults to on. Configure a trusted PEM CA chain with `SC_DSS_CA_BUNDLE` or an existing verified certificate fingerprint with `SC_DSS_CERT_SHA256`. The pin is checked before the first HTTP request on each connection. | The TLS test confirms that a mismatched pin blocks the login before it reaches DSS. Use the Ubuntu guide to check the university configuration. |

### Stream and authentication cleanup

DSS §5.3.1 documents `TEARDOWN` as the RTSP session control. Releasing OpenCV's FFmpeg capture closes its RTSP connection. On application shutdown, the backend uses §3.1.5 `POST /brms/api/v1.0/accounts/unauthorize` to release its existing DSS authentication session.

Stream tokens are kept in backend memory and appended to the RTSP query only for capture. The browser gets camera information, probe results, or JPEGs. Camera metadata strips manual URL passwords, query strings, and fragments. Browser preview requires an administrator key and an active classroom camera assignment. The API rechecks that assignment while previewing. Run shared deployments with institutional controls for classroom access, biometrics, and retention.

## API and testing

| Endpoint | Purpose |
| --- | --- |
| `GET /api/dahua/status` | Administrator DSS authentication check. |
| `GET /api/dahua/channels` | Administrator discovery of authorized video channels. `online: null` means DSS provided no recognized status. |
| `POST /api/dahua/probe` | Administrator test of a selected `channel_id` and optional `stream_type`. Returns frame metadata and safe diagnostics. |
| `GET /api/cameras/{camera_id}/health` | Administrator test of a saved manual or DSS source. |
| `GET /api/classrooms/{classroom_id}/preview` | Administrator stream of line-delimited JSON containing status or a base64-encoded JPEG. |
| `GET /api/cameras/{camera_id}/snapshot.jpg` | Existing role-scoped annotated image for a running agent. |

```bash
./.venv/bin/python -m pytest tests/test_dahua.py tests/test_camera_preview.py -q
./.venv/bin/python -m pytest -q
```

The automated suite uses mocked DSS responses. Follow the Ubuntu guide for a live test after trust is configured. Assign channels to rooms using the university's confirmed mapping. The preview checks connectivity and framing, while attendance, activity, and exam accuracy require separate evaluation on classroom footage.
