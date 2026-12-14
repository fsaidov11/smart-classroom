# Smart Classroom v0.3 — Ubuntu 22.04/24.04 LTS guide

## Status and scope

This development build supports DSS sign-in, authorized channel discovery, camera registration, and live preview. The backend requests a fresh DSS stream when a capture opens or reconnects. An administrator assigns each saved camera to its classroom. Automated tests use mocked DSS responses. Live access requires a permitted network and a trusted DSS certificate.

## 1. Install

Extract the ZIP in your home directory (not a public web directory), open Terminal:

```bash
cd ~/Desktop/Smart_Classroom_v0.3_Ubuntu/smart_classroom  # adjust to your installation
chmod +x install_ubuntu.sh install_ai_ubuntu.sh start_ubuntu.sh
./install_ubuntu.sh
./install_ai_ubuntu.sh
```

The installer installs Python, FFmpeg, OS libraries, creates `.venv`, installs backend dependencies, creates `.env` with randomized application keys (only if absent), and runs unit tests. `install_ai_ubuntu.sh` separately installs model dependencies; it may require an internet connection and model downloads. `insightface>=2.0` in the inherited AI requirements may not be available from PyPI on all Linux/Python combinations. If installation fails, check the actual package/version and project model compatibility rather than assuming it succeeded. Python 3.10–3.13 is supported by the installer's version check, but package wheel availability depends on your system. Prefer Ubuntu's system Python on 22.04/24.04.

If `python3 -m venv` fails, install the matching `python3-venv` package. If you need a specific Python interpreter, set `SC_PYTHON=/path/to/python3.12 ./install_ubuntu.sh`.

## 2. Configure secrets and Dahua DSS

```bash
nano .env
```

Find and edit these lines (do not paste passwords into chat):

```dotenv
SC_DSS_BASE_URL=https://YOUR-AUTHORIZED-DSS-SERVER:4443
SC_DSS_USERNAME=YOUR_USERNAME
SC_DSS_PASSWORD=YOUR_PASSWORD
SC_DSS_VERIFY_TLS=true
# SC_DSS_CA_BUNDLE=/path/to/institution-ca.pem
# SC_DSS_CERT_SHA256=verified-fingerprint-for-this-dss-server
SC_INSIGHTFACE_CTX_ID=-1
```

Use the URL and port provided by your administrator. Keep `.env` private (`chmod 600 .env`). If TLS validation fails, ask university IT for the issuer certificate chain in PEM format and the DSS hostname covered by the certificate. Set `SC_DSS_CA_BUNDLE` to the PEM file, set `SC_DSS_VERIFY_TLS=true`, and restart the backend.

Check the certificate from Ubuntu using the hostname and CA file provided by IT.

```bash
DSS_HOST=dss.example.edu
DSS_PORT=4443
DSS_CA=/path/to/institution-ca.pem
openssl s_client -connect "$DSS_HOST:$DSS_PORT" -servername "$DSS_HOST" \
  -verify_hostname "$DSS_HOST" -verify_return_error -CAfile "$DSS_CA" </dev/null
```

With CA verification, an issuer error calls for the trusted CA chain in `SC_DSS_CA_BUNDLE` and any missing intermediates on the DSS server. The certificate's Subject Alternative Name must cover the hostname or IP in `SC_DSS_BASE_URL`.

If you already have a verified SHA-256 certificate fingerprint for the same DSS server, set `SC_DSS_CERT_SHA256` and keep `SC_DSS_VERIFY_TLS=true`. Use one trust method. The client verifies the exact pinned certificate on every HTTPS connection before sending login data. Verify and update the fingerprint with your administrator after certificate rotation.

## 3. Start and verify

```bash
./start_ubuntu.sh
```

Visit `http://127.0.0.1:8000` for the dashboard or `http://127.0.0.1:8000/docs` for the API. In another terminal in the project directory, use the local settings to check DSS without printing the administrator key.

```bash
./.venv/bin/python - <<'PY'
import httpx
from app.config import Settings

headers = {"X-API-Key": Settings().api_key}
with httpx.Client(base_url="http://127.0.0.1:8000", headers=headers, timeout=30) as api:
    for path in ("/api/dahua/status", "/api/dahua/channels"):
        response = api.get(path)
        data = response.json()
        print(path, response.status_code, {key: data[key] for key in ("authenticated", "count", "detail") if key in data})
PY
```

To verify an authorized camera end to end, sign in to the dashboard with the administrator key and open **Administration → Classrooms & cameras**.

1. Choose **Dahua DSS** as the source type. Use **Reload channels** to request a fresh list or retry after fixing a connection error. Check the channel names and availability against the DSS client.
2. Select the intended channel and click **Test channel**. A successful test shows the decoded frame size.
3. Enter a camera name and click **Add camera**, or use the matching saved camera if it is already present. The **Test** button on a saved camera repeats the check.
4. Select that camera in the **Camera** field on the correct classroom row. Click **Preview** and confirm the image shows the intended classroom. Click **Stop preview** when finished.
5. Start an authorized attendance, activity, or exam session for that room to check the existing annotated agent view. Stop the session when validation is complete.
6. After letting the DSS session idle, reload the channel list and confirm discovery succeeds again.

DSS device-tree and live-view permissions can differ. An HTTP 200 with `count: 0` means the filtered tree returned no recognized video channels. A DSS code `1103` identifies a permission denial. Use the endpoint details and backend log to diagnose other failures. Playback first tries `SC_DSS_STREAM_TYPE` (`1` for main, `2` for substream). If its addresses deliver no frame, playback tries the other stream profile.

## 4. Your classroom recordings

Place the recordings in a private local folder, such as `~/smart_classroom_videos`, not inside Git:

- `ai_machine_learning.dav` — attendance and activity analysis
- `software_engineering.dav` — attendance and activity analysis
- `IMG_7236 (2).MOV` — exam invigilator analysis

Inspect media:

```bash
ffprobe -v error -show_entries format=duration -show_entries stream=codec_name,width,height -of json "$HOME/smart_classroom_videos/ai_machine_learning.dav"
```

If your FFmpeg cannot decode the proprietary DAV container, export it from Dahua software or convert a supported stream with FFmpeg. Renaming `.dav` to `.mp4` is not conversion. The videos and student photos are **not embedded** in this distributable project archive. Enroll photos with the existing administrator workflows and check the course roster before starting recognition. Do not interpret a missing match as confirmed absence.

## 5. Ubuntu camera and GPU notes

- For a local USB camera, Linux usually exposes `/dev/video0`; check `ls -l /dev/video*` and `v4l2-ctl --list-devices` (install `v4l-utils` if needed). `source=0` is a local webcam only, not a DSS channel.
- For Dahua DSS use the authenticated API channel ID; do not assume camera IP and DSS server IP are interchangeable.
- CPU inference is the default (`SC_INSIGHTFACE_CTX_ID=-1`). NVIDIA acceleration needs a working proprietary driver, compatible CUDA/cuDNN, and an appropriate ONNX Runtime GPU package; installing `onnxruntime-gpu` alone does not guarantee acceleration.
- Do not bind to `0.0.0.0` or expose port 8000 to the internet without HTTPS reverse proxy, appropriate authentication, firewall and institutional approval. For access from another machine on a trusted LAN, set `SC_BIND_HOST=0.0.0.0 ./start_ubuntu.sh` only after security review.

## 6. Common failures

- `ModuleNotFoundError`: verify `.venv` exists and install the missing dependency into `.venv`.
- `ffprobe: command not found`: `sudo apt install ffmpeg`.
- `DSS 401/403`: check own credentials, role privileges, token and authorized channels.
- `DSS unreachable`: connect to the campus network/VPN; check DNS, firewall, URL, port, and TLS trust.
- `No channels`: confirm DSS device-tree permissions; API tree schema may differ by DSS release.
- `No faces`: verify enrolled photos, session roster, camera angle, face size and model weights.
- `InsightFace installation fails`: dependency compatibility requires additional investigation; do not assume the AI is functional because the backend tests pass.

## 7. Tests and limitations

Run `./.venv/bin/python -m pytest -q` for the full suite or `./.venv/bin/python -m pytest tests/test_dahua.py tests/test_camera_preview.py -q` for the camera tests. Live media verification and biometric accuracy evaluation require separately authorized testing. Exam alerts and activity observations require human interpretation.
