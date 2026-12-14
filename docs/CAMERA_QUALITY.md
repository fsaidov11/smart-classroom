# Better pictures from the DII cameras

What we measured on 11 Dec 2026 (Lab 1, 26 real frames):
- The cameras send 2688×1520 (4 MP) at ~18 fps over DSS. The app already uses the **main stream** (`SC_DSS_STREAM_TYPE=1`); never switch the exam rooms to the sub-stream.
- Software contrast boost (CLAHE) found **no extra faces** (112 vs 112), so it is not switched on. Super-resolution
  needs a GPU and still cannot recover a 20-pixel face. **The gain has to come from the camera itself.**
- The limits we see: bright windows behind students (faces in shadow), motion blur on hands (phones), fisheye
  edges where back-row faces are ~25–35 px wide.

## Settings for DII IT (camera web page or DSS → Device → Camera settings)

Change one thing at a time and compare a still in the Rooms page before and after.

| Setting | Set to | Why |
|---|---|---|
| Stream | Main stream, 2688×1520, **15 fps** | resolution is what makes small faces recognisable; 15 fps is enough |
| Codec / bitrate | H.264 (or H.265) **CBR 8192–10240 kbit/s** | low bitrate turns moving hands and faces into blocks; this is the biggest cheap win |
| I-frame interval | 15 (= 1 s) | quicker recovery after movement |
| Shutter | **1/100 s or faster** (1/200 if the room is bright) | sharp hands and phones instead of motion blur |
| Exposure mode | manual shutter, gain limit ~50–60 | auto mode slows the shutter indoors and blurs movement |
| WDR | **On, level 50** (labs with windows) | faces in front of the bright windows stop being dark silhouettes |
| Sharpness | ~40–50 (default is often over-sharpened) | over-sharpening adds halos that hurt face recognition |
| 3D noise reduction | ~50 | less grain, without smearing faces |
| Day/night | Color (no IR) during exams | IR switches to black-and-white and changes faces |
| Smart codec / H.265+ / H.264+ | **Off** for exam rooms | "smart" codecs drop detail in moving areas to save space |

## Placement (the biggest factor for faces)

Faces are recognised reliably from about 40 px wide and above; back-row faces in the corner fisheye cameras are
often 25–35 px. Options, best first:
1. A second camera at the **front wall, facing the students**, at head height + 1 m (faces frontal, large).
2. If not, aim/zoom the existing camera so the rows fill the picture (less floor and ceiling).
3. Light: the room lights on, blinds half down, so faces are not backlit by the windows.

## In the app

- Rooms page: compare stills before/after a setting change.
- Settings → Cameras → **Test**: shows the resolution the camera really sends.
- After changing settings, run one 2-minute test exam per room and check Students → face matches.

Sources: IP Cam Talk Cliff Notes (https://ipcamtalk.com/wiki/ip-cam-talk-cliff-notes), Frigate face-recognition
guidance (https://github.com/blakeblackshear/frigate/discussions/20856), Ajax camera settings guide
(https://ajax.systems/blog/the-ultimate-guide-to-camera-settings/), and our own measurements.
