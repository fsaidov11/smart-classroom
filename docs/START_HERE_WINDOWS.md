# Smart Classroom v0.3 — Windows setup and Dahua DSS connection

## What is ready and what is not

The backend includes attendance, activity, and exam agents, manual student/course administration, recorded-video sources, and a DSS client for authentication, authorized device-tree discovery, and stream probing. Automated tests passed **65, with 1 skipped** in the packaging environment. This is **not** proof that the university DSS server, actual recognition accuracy, or all AI model dependencies work on your PC. The live DSS connection has not been tested against your institution.

## 1. Install prerequisites

- Python 3.13 (or compatible 3.10+), Git optional, FFmpeg including `ffprobe` on PATH.
- A Windows computer that can reach your institution's DSS server, possibly only on campus/VPN.
- An account authorized by the administrator to view the four classroom channels.

Open PowerShell in the extracted `smart_classroom` directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ai.txt
Copy-Item .env.example .env
```

Edit `.env` using Notepad. Replace `SC_API_KEY=change-me` with a long random key. Add your **own** DSS username/password; never paste them into chat or commit `.env` to Git:

```dotenv
SC_DSS_BASE_URL=https://YOUR-DSS-SERVER:4443
SC_DSS_USERNAME=YOUR_USERNAME
SC_DSS_PASSWORD=YOUR_PASSWORD
SC_DSS_VERIFY_TLS=true
```

The port and URL are examples; use the administrator-provided DSS server address. If TLS fails because of an institutional certificate, ask IT for the trusted CA/certificate rather than disabling verification. The earlier Postman environment contains a password: do not reuse or publish that file.

## 2. Start

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the dashboard or `http://127.0.0.1:8000/docs` for API documentation.

The backend requires the `X-API-Key` header for protected routes. In `/docs`, use **Authorize** if available or call endpoints with PowerShell:

```powershell
$headers = @{ 'X-API-Key' = 'YOUR_SC_API_KEY' }
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/dahua/status' -Headers $headers
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/dahua/channels' -Headers $headers
```

If your DSS account has permission, `/channels` will list recognized video channel IDs from the DSS device tree. Different DSS versions can return different tree shapes: if it returns zero channels, inspect the DSS client and ask the administrator to confirm device-tree and live-view privileges. This endpoint **does not grant** permissions.

To test a known channel:

```powershell
$body = @{ channel_id = 'YOUR_CHANNEL_ID'; stream_type = 2 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/dahua/probe' -Headers $headers -ContentType 'application/json' -Body $body
```

The backend keeps DSS stream URLs and tokens. In the dashboard, choose **Dahua DSS** under **Administration → Classrooms & cameras**, test and save the channel, then assign it to the correct classroom. Use **Preview** to open the assigned feed. The backend requests a fresh stream when a camera reconnects.

## 3. Prepare the three recordings

Keep recordings in a local, access-restricted directory (do not upload to public GitHub). The supplied videos were inspected:

| File | Length | Video | Resolution |
|---|---:|---|---|
| ai_machine_learning.dav | 603 seconds | HEVC/H.265 | 2688×1520 |
| software_engineering.dav | 273 seconds | HEVC/H.265 | 2688×1520 |
| IMG_7236 (2).MOV | ~41.08 seconds | H.264 | 1280×720 |

The recordings are readable by the FFprobe installation in the packaging environment. Your FFmpeg installation must support HEVC. Video recognition accuracy has not been independently validated against manual ground truth.

For a video file, check metadata using:

```powershell
ffprobe -v error -show_entries format=duration -show_entries stream=codec_name,width,height -of json 'C:\path\to\ai_machine_learning.dav'
```

Use the dashboard's administration workflow to create classrooms, courses, sessions, and upload authorized student photos. Then choose recorded-video sources for attendance/activity/exam runs. See the main README for the application's API and import procedures. The supplied `Photos.zip` is **not** bundled into this project ZIP, to avoid redistributing student images.

## 4. Troubleshooting

- **401 / 403**: verify the Smart Classroom API key, then DSS account and channel permissions.
- **DSS unreachable**: check campus network/VPN, server address, firewall, and TLS trust.
- **DSS login succeeds but no channels**: account may lack tree permission, or tree schema may differ.
- **Probe fails**: verify channel ID, stream permissions, DSS media service, and RTSP reachability.
- **AI model not available**: check `requirements-ai.txt`, model downloads, and model licensing.
- **No recognized faces**: confirm student photos are enrolled, selected course roster is correct, and video faces are large/clear enough.

## 5. Remaining production tasks

Production validation includes verified TLS to DSS, evaluation against labeled classroom recordings, institutional access and security review, load testing, and end-to-end Windows verification.
