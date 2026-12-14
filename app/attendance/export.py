"""Attendance exports: CSV (always) and PDF (needs the optional `reportlab` package)."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from app.vision.annotate import fmt_offset

CSV_COLUMNS = ["student_number", "full_name", "status", "state", "verification", "first_recognized_at",
               "video_time", "similarity", "note"]


def _when(r: dict) -> str:
    """Recognition time in the server's local time zone (the database keeps UTC)."""
    t = r.get("recognized_at")
    if not isinstance(t, datetime):
        return str(t) if t else ""
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def to_csv(summary: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CSV_COLUMNS)
    for r in summary["students"]:
        w.writerow([r["student_number"], r["full_name"], r["status_label"], r["state"], r["verification"] or "",
                    _when(r), fmt_offset(r["video_time_s"]) if r.get("video_time_s") is not None else "",
                    f"{r['similarity']:.3f}" if r["similarity"] is not None else "", r["note"] or ""])
    return buf.getvalue()


def to_pdf(summary: dict) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:  # optional dependency
        raise RuntimeError("PDF export needs: pip install reportlab") from exc

    st = getSampleStyleSheet()
    small = st["BodyText"].clone("small", fontSize=8, leading=10)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=f"Attendance {summary['course']['code']}")
    c = summary["counts"]
    head = [
        Paragraph(f"Attendance - {summary['course']['code']} {summary['course']['name']}", st["Title"]),
        Paragraph(f"Session {summary['session_id']} &middot; classroom {summary['classroom']} &middot; "
                  f"status <b>{summary['status']}</b> &middot; source: {summary.get('source') or ''}", small),
        Paragraph(f"Enrolled {summary['total_enrolled']} &middot; present {c['present']} &middot; "
                  f"pending verification {c['needs_review']} &middot; not automatically recognized "
                  f"{c['not_recognized']} &middot; absent {c['absent']} &middot; excused {c['excused']}"
                  + (f" &middot; attendance {summary['attendance_percent']}%" if summary.get('attendance_percent')
                     is not None else ""), small),
        Spacer(1, 4 * mm),
    ]
    tz = datetime.now().astimezone().strftime("%z")
    bold = st["BodyText"].clone("bold", fontSize=7.5, leading=9, fontName="Helvetica-Bold")
    rows = [[Paragraph(h, bold) for h in ("#", "Student ID", "Name", "Status",
                                           f"First recognized at (UTC{tz[:3]}:{tz[3:]})", "Similarity", "Verification")]]
    for i, r in enumerate(summary["students"], 1):
        when = _when(r)[:19]
        vt = f"<br/>video {fmt_offset(r['video_time_s'])}" if r.get("video_time_s") is not None else ""
        rows.append([str(i), Paragraph(r["student_number"], small), Paragraph(r["full_name"], small),
                     Paragraph(r["status_label"], small), Paragraph((when + vt) or "-", small),
                     f"{r['similarity']:.2f}" if r["similarity"] is not None else "-",
                     Paragraph(r["verification"] or "-", small)])
    t = Table(rows, repeatRows=1, colWidths=[8 * mm, 34 * mm, 36 * mm, 30 * mm, 30 * mm, 18 * mm, 26 * mm])
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 7.5),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bbbbbb")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    foot = [Spacer(1, 4 * mm), Paragraph(
        "'Not automatically recognized' means the camera did not confirm the student; it is not an absence "
        "until a teacher finalizes the session. Similarity is the face-match score (0-1), not a probability.", small)]
    doc.build(head + [t] + foot)
    return buf.getvalue()
