# Deploying Smart Classroom · Exam Proctor

Three ways to run it, from "today on this Mac" to "every exam room, all year".

| | Who can open it | Rooms at once | Effort |
|---|---|---|---|
| A. This Mac (running now) | only this Mac | 1 room at ~1 picture/s | done |
| B. This Mac + Cloudflare Tunnel | anyone you allow, by link | 1 room | 15 min |
| C. Campus server (Ubuntu, Docker or systemd) + Cloudflare Tunnel | mentors and admins anywhere | 4+ rooms (GPU) | half a day |

Measured: one 4 MP DSS frame (2688×1520, 15 people) takes 1.1 s through detection, faces, head pose
and recognition on an Apple M3 Pro CPU. An NVIDIA GPU (RTX 3060 or better, `onnxruntime-gpu`) makes
that about 0.1–0.2 s, enough for 4 rooms at 2 pictures per second.

---

## A. This Mac (local)

```bash
cd ~/Documents/smart_classroom_work
./run_local.sh                      # http://127.0.0.1:8000/proctor
```

- `.env` holds the DSS login, the media-host fix (`SC_DSS_MEDIA_HOST`, port 9100) and `SC_OPEN_ACCESS=true`
  (no keys). Open access is safe only because the server listens on 127.0.0.1.
- Data: `data/smart_classroom.db` (students, exams, alerts) and `data/private/` (photos, evidence clips).
- Tests: `~/Documents/.sc_venv/bin/python -m pytest -q`

Start automatically at login (optional):

```bash
cat > ~/Library/LaunchAgents/tj.proctor.plist <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>tj.proctor</string>
  <key>ProgramArguments</key><array><string>/Users/faridun/Documents/smart_classroom_work/run_local.sh</string></array>
  <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/Users/faridun/Documents/smart_classroom_work/server.log</string>
  <key>StandardErrorPath</key><string>/Users/faridun/Documents/smart_classroom_work/server.log</string>
</dict></plist>
PLIST
launchctl load ~/Library/LaunchAgents/tj.proctor.plist
```

## B. Share it from this Mac with a Cloudflare Tunnel

`cloudflared` is already installed. Before anything leaves this Mac, switch keys back on:

1. In `.env`: delete `SC_OPEN_ACCESS=true`, set long random `SC_API_KEY` (admin) and `SC_SUPERVISOR_KEY`
   (mentors): `python3 -c "import secrets;print(secrets.token_urlsafe(24))"`. Restart `./run_local.sh`.
2. Quick test link (random `trycloudflare.com` address, dies when you close it):
   `cloudflared tunnel --url http://127.0.0.1:8000`
3. Permanent address on your domain (needs the domain in Cloudflare):
   ```bash
   cloudflared tunnel login
   cloudflared tunnel create proctor
   cloudflared tunnel route dns proctor proctor.YOURDOMAIN
   cloudflared tunnel run --url http://127.0.0.1:8000 proctor
   ```
4. Strongly recommended: Cloudflare Zero Trust → Access → Application for `proctor.YOURDOMAIN`,
   policy "emails in list" (mentors and admins). Then the page is behind a login before the app keys.

## C. Campus server (production)

Best place: a PC or server **inside the DII network**, next to the DSS server. Then video comes over
the LAN (remove `SC_DSS_MEDIA_HOST`/`SC_DSS_MEDIA_PORT` from `.env`) and nothing depends on the public port 9100.

Minimum: Ubuntu 22.04/24.04, 8 cores, 16 GB RAM, 200 GB disk (evidence clips). Recommended for 4 rooms:
an NVIDIA GPU (RTX 3060 12 GB or better).

### Option 1: Docker (simplest to update)

```bash
sudo apt install -y docker.io docker-compose-v2
git clone <your repo> smart_classroom && cd smart_classroom      # or copy the folder
cp .env.example .env && nano .env      # keys, SC_DSS_* login, NO SC_OPEN_ACCESS
mkdir -p data models && cp /path/to/backup/smart_classroom.db data/   # optional: bring the database
docker compose up -d --build
docker compose logs -f proctor         # first exam downloads the models (~350 MB) into ./models
```

With a Cloudflare Tunnel token (Zero Trust → Networks → Tunnels → Create → Docker → copy the token):
put `TUNNEL_TOKEN=...` in `.env`, point the tunnel's public hostname at `http://localhost:8000`, then
`docker compose --profile tunnel up -d`.

GPU: install the NVIDIA container toolkit, change `onnxruntime` to `onnxruntime-gpu` in
`requirements-ai.txt`, set `SC_INSIGHTFACE_CTX_ID=0`, add `gpus: all` under the `proctor` service.

Second look for phones lying flat (OWLv2, ~620 MB, not downloaded automatically). Without it the app
runs, just without this check. Copy `models/owlv2/` from the Mac, or download it on the server:
```bash
mkdir -p models/owlv2 && cd models/owlv2
for f in config.json preprocessor_config.json special_tokens_map.json tokenizer_config.json vocab.json merges.txt model.safetensors; do
  curl -L -O "https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/main/$f"; done
```
Measured ~0.45 s per look on the Mac (in a background thread); a GPU should be several times faster (estimate, check on the server). Phone score cut-off: `SC_OWL_THRESHOLD` (0.3; real phones scored 0.44–0.70, pens and mice 0.19 or less).

Note: the Dockerfile was written but not built on the development Mac (Docker is not installed there).
Run `docker compose build` once on the server and send the output if a step fails.

### Option 2: systemd without Docker

```bash
./install_ubuntu.sh && ./install_ai_ubuntu.sh   # venv + requirements (already in the project)
sudo apt install -y ffmpeg
sudo tee /etc/systemd/system/proctor.service >/dev/null <<'UNIT'
[Unit]
Description=Smart Classroom Exam Proctor
After=network-online.target
[Service]
User=proctor
WorkingDirectory=/opt/smart_classroom
ExecStart=/opt/smart_classroom/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl enable --now proctor
```

Then publish it with `cloudflared` as in B (install it as a service: `sudo cloudflared service install <token>`).

## Checklist before real exams

- [ ] `SC_OPEN_ACCESS` is not set; admin and mentor keys are long and random
- [ ] Cloudflare Access (or campus VPN) in front of the public address
- [ ] Every student has 2–4 photos (Students page shows "Ready")
- [ ] Criteria set for computer-lab and paper exams
- [ ] One dry run per room: start an exam, walk around, hold a phone, check the clip arrives
- [ ] Students are told the room is monitored (privacy notice); evidence is deleted after 30 days by default
- [ ] Backups: `data/` folder nightly (database + photos + evidence)

## Lesson notes (sound from the cameras)

The cameras send sound (G.711, 8 kHz). Lessons record sound only (~20 MB an hour, `data/private/recordings/class_<id>`),
exams record video with sound. When a lesson ends, the server transcribes it with Whisper large-v3-turbo on this
computer (about 5 minutes for a 90-minute lesson on the Mac) and writes the notes on the lesson's "Notes & report" tab.

- Speech model on the Mac: put `config.json` and `weights.safetensors` from
  `https://huggingface.co/mlx-community/whisper-large-v3-turbo` into `models/whisper-large-v3-turbo/` (1.6 GB).
- Written notes, key ideas, questions and homework: set `SC_ANTHROPIC_API_KEY` in `.env` (or sign in with
  `ant auth login`). Without it the notes are offline: the most informative sentences and words.
- Russian and English transcribe well; Tajik is weaker. A microphone closer to the teacher helps most.

## DII server (since 17 December 2026)

The project runs on the DII server, inside the DII network only. The Cloudflare short link, gateway Worker,
VPC service and tunnel were removed.

- Folder on the server: `~/smart-classroom` (`src/` code, `data/`, `models/`, `.env`, `run.sh`).
- Image: `deploy/dii/Dockerfile` (CPU only: no torch/OWLv2, no Whisper, no Chromium; reports open as a
  print-ready page). Start or restart: `./run.sh`. It is published on port 80 through the server's Traefik.
- Update: copy the new `app/` into `src/app`, then `cd src && docker build -f deploy/dii/Dockerfile -t smart-classroom:lite .`
  and `cd .. && ./run.sh`. Watch the free disk while building.
- Keys: set in the server's `.env`. `SC_OPEN_ACCESS` stays false.
