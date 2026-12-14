"""Inspect a recording before analysis, and optionally convert it without re-encoding.

    python scripts/inspect_video.py lecture.dav
    python scripts/inspect_video.py lecture.dav --decode-seconds 60       # check more of the file
    python scripts/inspect_video.py lecture.dav --remux lecture.mp4        # stream copy into MP4

Reports container, codec, resolution, frame rate, duration, start time, audio, size and decode
errors (ffmpeg decodes the first N seconds and every error line is counted). Needs ffmpeg and
ffprobe on PATH (Windows: winget install Gyan.FFmpeg). Stream copying (-c copy) keeps the original
picture exactly and takes seconds; the platform can also read most .dav files directly through
OpenCV's FFmpeg backend, so conversion is optional (useful for players and browsers).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path


def need(tool: str) -> str:
    p = shutil.which(tool)
    if not p:
        sys.exit(f"{tool} not found on PATH. Install FFmpeg (Windows: winget install Gyan.FFmpeg) and reopen the terminal.")
    return p


def probe(path: Path) -> dict:
    r = subprocess.run([need("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ffprobe could not read the file: {r.stderr.strip()[:500]}")
    return json.loads(r.stdout)


def rate(s: str | None) -> float | None:
    try:
        f = Fraction(s)
        return round(float(f), 3) if f else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def decode_check(path: Path, seconds: float) -> tuple[int, list[str], float]:
    cmd = [need("ffmpeg"), "-v", "error", "-t", str(seconds), "-i", str(path), "-map", "0:v:0", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    # count frames actually decoded in that span
    c = subprocess.run([need("ffprobe"), "-v", "error", "-read_intervals", f"%+{seconds}", "-select_streams", "v:0",
                        "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        frames = int(c.stdout.strip().split(",")[0])
    except ValueError:
        frames = -1
    return frames, lines, seconds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--decode-seconds", type=float, default=20)
    ap.add_argument("--remux", type=Path, help="write an MP4 copy without re-encoding")
    ap.add_argument("--json", type=Path, help="also save the report as JSON")
    a = ap.parse_args()
    if not a.video.is_file():
        sys.exit(f"file not found: {a.video}")

    info = probe(a.video)
    fmt = info.get("format", {})
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    au = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    rep = {
        "file": a.video.name, "size_mb": round(a.video.stat().st_size / 1e6, 1),
        "container": fmt.get("format_long_name") or fmt.get("format_name"),
        "duration_s": float(fmt["duration"]) if fmt.get("duration") else None,
        "start_time_s": float(fmt["start_time"]) if fmt.get("start_time") else None,
        "bit_rate_kbps": round(int(fmt["bit_rate"]) / 1000) if fmt.get("bit_rate") else None,
        "video": None if v is None else {
            "codec": v.get("codec_name"), "profile": v.get("profile"), "width": v.get("width"), "height": v.get("height"),
            "pix_fmt": v.get("pix_fmt"), "r_frame_rate": rate(v.get("r_frame_rate")), "avg_frame_rate": rate(v.get("avg_frame_rate")),
            "time_base": v.get("time_base"), "nb_frames": v.get("nb_frames")},
        "audio": [{"codec": s.get("codec_name"), "sample_rate": s.get("sample_rate"), "channels": s.get("channels")} for s in au],
        "notes": [],
    }
    st = rep["start_time_s"]
    if st and st > 1e9 and (fmt.get("format_name") or "") in ("dhav", "dav"):
        # Dahua recorders store the on-screen clock (local time, no zone) as the start time.
        from datetime import datetime, timezone

        rep["recorder_clock_start"] = datetime.fromtimestamp(st, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rep["notes"].append("recorder_clock_start is the recorder's local clock at the first frame (no time zone); "
                            "use it as the session's 'clock time of the first frame' with your UTC offset")
    if v is None:
        rep["notes"].append("no video stream")
    else:
        if rep["video"]["r_frame_rate"] and rep["video"]["avg_frame_rate"] and \
                abs(rep["video"]["r_frame_rate"] - rep["video"]["avg_frame_rate"]) > 1:
            rep["notes"].append("r_frame_rate and avg_frame_rate differ: the recorder writes irregular timestamps; "
                                "the platform samples by timestamp, not by frame count")
        frames, errors, secs = decode_check(a.video, a.decode_seconds)
        rep["decode_check"] = {"seconds": secs, "frames_decoded": frames, "error_lines": len(errors), "first_errors": errors[:5]}
        if frames > 0:
            rep["decode_check"]["measured_fps"] = round(frames / secs, 2)
    print(json.dumps(rep, indent=1))
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1))
    if a.remux:
        cmd = [need("ffmpeg"), "-v", "error", "-y", "-i", str(a.video), "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
               "-movflags", "+faststart"]
        if v is not None and v.get("codec_name") == "hevc":
            cmd += ["-tag:v", "hvc1"]  # lets Apple players open HEVC in MP4
        r = subprocess.run(cmd + [str(a.remux)], capture_output=True, text=True)
        if r.returncode != 0:
            print("stream copy failed, the container may need re-encoding:", r.stderr.strip()[:500])
            return 1
        print(f"stream-copied to {a.remux} ({a.remux.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
