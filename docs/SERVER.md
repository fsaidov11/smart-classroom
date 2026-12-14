# Server for 4 or more exam rooms at the same time

## What one room costs (measured 11 Dec 2026)

| | Measured |
|---|---|
| DSS camera stream | 2688×1520 (4 MP), ~18 fps, H.264/H.265, ~4–8 Mbit/s per camera |
| Full AI pipeline per picture (people, phones, faces, head pose, recognition, body pose, close-up hand scans) | **0.14–0.20 s on an Apple M3 Pro with CoreML** (1.1 s on CPU only) |
| Pictures needed | 2 per second per room for exact gaze timing (1 per second is the minimum) |
| Evidence per event | MP4 ~0.4 MB + GIF ~1.6 MB + JPEG ~0.06 MB ≈ 2 MB |

So 4 rooms × 2 pictures/s = 8 pictures per second. The Mac does about 5 per second at best and
also has to decode the video, so it runs 1 room well, 2 at the limit: **4+ rooms need a GPU server**.
On an NVIDIA GPU the same pipeline runs in roughly 0.08–0.15 s per picture (estimate for ONNX Runtime + CUDA,
to be confirmed with `scripts/proctor_demo.py` on the chosen machine), so one mid-range GPU covers 4–6 rooms.
Decoding four 4 MP streams continuously also needs CPU cores: about 1 core per camera.

## Recommended machine (4–6 rooms)

| Part | Recommended | Why |
|---|---|---|
| GPU | **NVIDIA RTX 4070 Super 12 GB** (or RTX 4080 16 GB / RTX A4000 16 GB) | all models together need ~3–4 GB VRAM per process; headroom for 6 rooms |
| CPU | 16 cores: AMD Ryzen 9 7950X / Intel Core i9-14900 (or Xeon/EPYC 16c) | 4–6 camera decodes + tracking + clip encoding |
| RAM | 64 GB DDR5 | frame buffers, 6 clip ring buffers, database |
| System disk | 2 TB NVMe SSD | OS, models, database, recent evidence |
| Evidence disk | 4 TB HDD (or NAS) | ~2 MB per event; 4 rooms × 3 exams/day × ~50 events ≈ 36 GB per month, kept 30 days |
| Network | 1 Gbit/s wired, **inside the DII network, next to the DSS server** | 4–6 × 8 Mbit/s of video stays on the LAN; no dependency on the public port 9100 |
| Power | UPS 1500 VA | an exam must not stop because of a power dip |
| OS | Ubuntu Server 24.04 LTS, NVIDIA driver 550+, Docker + NVIDIA container toolkit | see DEPLOY.md |

Budget option (4 rooms at 1 picture/s): RTX 4060 Ti 16 GB, 12-core CPU (Ryzen 9 7900), 32 GB RAM, 1 TB NVMe.

More than 6 rooms: add a second GPU and run one app process per GPU (rooms split between them),
or a datacenter GPU (NVIDIA L4 24 GB) in a 2U server. 10–12 rooms ≈ 2 × RTX 4070 Super or 1 × L40S.

## Cloud instead of campus?

Possible with a GPU VM (for example an NVIDIA L4 instance), but every camera then streams ~8 Mbit/s
from campus to the cloud all exam long (4 rooms ≈ 32 Mbit/s upload, 6 rooms ≈ 50 Mbit/s), and the
DSS port must stay reachable from outside. A machine on campus is cheaper over a year and more
reliable. Cloudflare itself cannot run the AI (Workers have no GPU, Python vision or long video
loops); use Cloudflare only as the front door: Tunnel + Access for the mentor and admin pages.

## After it is installed

1. `docker compose up -d --build` with `onnxruntime-gpu`, `SC_INSIGHTFACE_CTX_ID=0`, `SC_EXAM_SAMPLE_INTERVAL_S=0.5`, `SC_EXAM_PHONE_SCAN=8` (close-up hand scans per picture: more = phones in hands found sooner; the Mac uses 4).
2. Benchmark: `python scripts/proctor_demo.py exam.mp4 --out results/bench` and check the seconds per picture.
3. Start 4 exams on the 4 rooms at once for 10 minutes; watch `nvidia-smi` and the "Exam time" counters keep pace.
