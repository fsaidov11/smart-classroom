"""One-page PDF reports for the administration: an exam report and a class report.

Plain document style: white page, dark ink, one blue accent, a row of key figures, one sentence of conclusion, then
short tables. Rendered by headless Chromium (Playwright), so what you see in the HTML is what prints.
"""
from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone

E = html.escape

CSS = """
@page { size: A4; margin: 16mm 16mm 18mm; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif; color: #1B1F24; font-size: 10pt; line-height: 1.45; }
.label { color: #2F5BD3; font-size: 8.5pt; font-weight: 600; letter-spacing: .02em; margin: 0; }
h1 { font-size: 19pt; font-weight: 600; line-height: 1.2; margin: 1.5mm 0 1mm; }
.meta { color: #5B616B; margin: 0; }
.figs { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid #D9DCE1; border-bottom: 1px solid #D9DCE1; margin: 6mm 0 5mm; }
.fig { padding: 3.5mm 4mm 3.5mm 0; }
.fig + .fig { border-left: 1px solid #EEF0F3; padding-left: 4mm; }
.fig .v { font-size: 17pt; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.15; }
.fig .v small { font-size: 9.5pt; font-weight: 400; color: #5B616B; }
.fig .k { color: #5B616B; font-size: 8.5pt; margin-top: .5mm; }
.verdict { font-size: 10.5pt; margin: 0 0 2mm; max-width: 165mm; }
h2 { font-size: 10.5pt; font-weight: 600; margin: 7mm 0 2mm; }
table { width: 100%; border-collapse: collapse; font-size: 9pt; }
th { text-align: left; color: #5B616B; font-weight: 500; border-bottom: 1px solid #D9DCE1; padding: 1.4mm 3mm 1.4mm 0; }
td { border-bottom: 1px solid #EEF0F3; padding: 1.7mm 3mm 1.7mm 0; vertical-align: top; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.t { color: #5B616B; white-space: nowrap; font-variant-numeric: tabular-nums; }
.dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: 5px; vertical-align: 1px; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 8mm; }
ul { margin: 0; padding-left: 4.5mm; } li { margin: 0 0 1.2mm; }
.p { margin: 0; max-width: 170mm; }
.note { color: #5B616B; font-size: 8.5pt; margin-top: 8mm; border-top: 1px solid #EEF0F3; padding-top: 2.5mm; }
"""
LEVEL = {"review": ("#C6362F", "Review"), "watch": ("#B7791F", "Watch"), "ok": ("#2F855A", "Fine"),
         "needs attention": ("#C6362F", "Needs attention"), "fair": ("#B7791F", "Fair"), "good": ("#2F855A", "Good")}


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{E(title)}</title>"
            "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap'>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def _local(dt) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone()


def _figs(items: list[tuple[str, str]]) -> str:
    return "<div class='figs'>" + "".join(f"<div class='fig'><div class='v'>{v}</div><div class='k'>{E(k)}</div></div>"
                                          for v, k in items) + "</div>"


def _lvl(level: str) -> str:
    c, w = LEVEL.get(level, ("#8A9099", level.capitalize()))
    return f"<span class='dot' style='background:{c}'></span>{E(w)}"


def _mmss(s: float | None) -> str:
    s = int(s or 0)
    return f"{s // 60:02d}:{s % 60:02d}"


def _short(t: str, n: int = 120) -> str:
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0].rstrip(",.:;") + "…"


def _names(items: list[str]) -> str:
    items = [E(x) for x in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------ exam
def exam_report_html(db, exam_id: int) -> str:
    from sqlalchemy import select
    from app.agents.exam.service import ALERT_LABELS
    from app.models import Classroom, ExamAlert, ExamParticipant, ExamSession
    ex = db.get(ExamSession, exam_id)
    room = db.get(Classroom, ex.classroom_id)
    alerts = list(db.scalars(select(ExamAlert).where(ExamAlert.exam_id == exam_id).order_by(ExamAlert.video_time_s)))
    parts = list(db.scalars(select(ExamParticipant).where(ExamParticipant.exam_id == exam_id)))
    try:
        policy = (json.loads(ex.rules or "{}").get("policy") or {})
    except (ValueError, AttributeError):
        policy = {}
    kind = "Computer lab exam" if policy.get("exam_type") == "pc_lab" else "Paper exam"
    start, end = _local(ex.monitoring_started_at), _local(ex.monitoring_ended_at)
    mins = round((end - start).total_seconds() / 60) if start and end else None
    label = lambda a: ALERT_LABELS.get(a.type, a.type.replace("_", " ").capitalize())  # noqa: E731
    status = lambda a: getattr(a.status, "value", a.status)  # noqa: E731
    confirmed = [a for a in alerts if status(a) in ("event_confirmed", "escalated")]
    pending = [a for a in alerts if status(a) == "pending"]
    who = lambda a: a.person_label or ("Room" if a.track_id is None else f"Person #{a.track_id}")  # noqa: E731

    by_person = defaultdict(list)
    for a in alerts:
        by_person[a.student_id or who(a)].append(a)
    rows = []
    for p in sorted(parts, key=lambda p: -(p.score or 0)):
        evs = by_person.get(p.student_id or p.label, [])
        if not evs:
            continue
        reasons = [t for t, _ in Counter(label(a) for a in evs).most_common(2)]
        conf = sum(status(a) in ("event_confirmed", "escalated") for a in evs)
        rows.append(f"<tr><td>{E(p.label)}</td><td>{_lvl(p.level)}</td><td class='num'>{round(p.score or 0)}</td>"
                    f"<td>{E(', '.join(reasons))}</td><td class='num'>{conf} of {len(evs)}</td></tr>")
    flagged = len(rows)

    if confirmed:
        names = sorted({who(a) for a in confirmed})
        verdict = (f"The mentor confirmed {len(confirmed)} event{'s' if len(confirmed) != 1 else ''} for "
                   f"{len(names)} student{'s' if len(names) != 1 else ''}: {_names(names)}.")
    else:
        verdict = "The mentor confirmed no events."
    if pending:
        verdict += f" {len(pending)} event{'s' if len(pending) != 1 else ''} still wait for the mentor's review."

    conf_rows = "".join(f"<tr><td class='t'>{_mmss(a.video_time_s)}</td><td>{E(who(a))}</td><td>{E(label(a))}</td>"
                        f"<td>{E(_short((a.description or '').split(': ', 1)[-1]))}</td></tr>" for a in confirmed[:12])
    body = f"""
<p class='label'>Exam report</p>
<h1>{E(ex.exam_code)}</h1>
<p class='meta'>{E(room.name if room else '')} · {kind} · Mentor {E(ex.supervisor_name or '')}{' · ' + start.strftime('%d %B %Y, %H:%M') if start else ''}{'–' + end.strftime('%H:%M') if end else ''}{f' ({mins} min)' if mins else ''}</p>
{_figs([(str(len(parts)), 'Students seen'), (str(len(alerts)), 'Events raised'), (f"{len(confirmed)}", 'Confirmed by the mentor'), (str(flagged), 'Students with events')])}
<p class='verdict'>{verdict}</p>
{f"<h2>Students with events</h2><table><tr><th>Student</th><th>Level</th><th class='num'>Score</th><th>Main reasons</th><th class='num'>Confirmed</th></tr>{''.join(rows[:10])}</table>" if rows else ''}
{f"<h2>Confirmed events</h2><table><tr><th>Time</th><th>Student</th><th>Event</th><th>What the camera saw</th></tr>{conf_rows}</table>" if conf_rows else ''}
<p class='note'>Events are what the camera saw. A confirmed event was checked on video by the mentor; it is evidence for a
decision, not the decision itself. Score: 0 to 100, higher = more to review. Generated {datetime.now().strftime('%d %B %Y, %H:%M')} by Smart Classroom.</p>"""
    return _page(f"Exam report · {ex.exam_code}", body)


# ------------------------------------------------------------------ class
def class_report_html(db, session_id: int) -> str:
    from app.agents.activity.notes import lesson_report
    from app.attendance.service import session_summary
    from app.models import ClassSession, Classroom, Course
    cs = db.get(ClassSession, session_id)
    r = lesson_report(db, session_id)
    course, room = db.get(Course, cs.course_id), db.get(Classroom, cs.classroom_id)
    att, b, sp, n = r["attendance"], r["behaviour"], r["speech"], r["notes"] or {}
    rows = session_summary(db, cs).get("students", [])
    missing = [x["full_name"] for x in rows if x.get("state") in ("absent", "not_recognized", "needs_review")]
    when = _local(cs.scheduled_start)
    present = f"{att['present']}<small> of {att['enrolled']}</small>" if att["enrolled"] else "–"
    avg = f"{b['average']}<small> / 100</small>" if b["average"] is not None else "–"
    talk = f"{sp['speech_min']}<small> min</small>" if sp else "–"

    parts = []
    if att["enrolled"]:
        parts.append(f"{att['present']} of {att['enrolled']} students were present")
    if b["rated"]:
        parts.append(f"{b['good']} behaved well, {b['fair']} fair, {b['needs_attention']} need attention")
    verdict = ("; ".join(parts) + ".") if parts else "No attendance or behaviour data for this class."

    look = "".join(f"<tr><td>{E(x['name'])}</td><td>{_lvl(x['level'])}</td><td class='num'>{x['score']}</td></tr>"
                   for x in b["lowest"] if x["level"] != "good")
    ideas = "".join(f"<li>{E(x)}</li>" for x in (n.get("key_ideas") or [])[:8])
    qs = "".join(f"<li>{E(x)}</li>" for x in (n.get("questions_asked") or [])[:5])
    hw = n.get("homework") or ""
    body = f"""
<p class='label'>Class report</p>
<h1>{E(cs.title or f'Lesson {cs.id}')}</h1>
<p class='meta'>{E(course.name if course else '')} · {E(room.name if room else '')}{' · ' + when.strftime('%d %B %Y, %H:%M') if when else ''}</p>
{_figs([(present, 'Present'), (avg, 'Average behaviour'), (str(b['needs_attention']) if b['rated'] else '–', 'Need attention'), (talk, 'Teacher spoke')])}
<p class='verdict'>{E(verdict)}</p>
{f"<h2>Summary</h2><p class='p'>{E(n['summary'])}</p>" if n.get('summary') else ''}
{f"<div class='cols'><div><h2>Key ideas</h2><ul>{ideas}</ul></div><div>{f'<h2>Homework</h2><p class=p>{E(hw)}</p>' if hw else ''}{f'<h2>Questions asked</h2><ul>{qs}</ul>' if qs else ''}</div></div>" if ideas or hw or qs else ''}
{f"<h2>Students to look at</h2><table><tr><th>Student</th><th>Behaviour</th><th class='num'>Rating</th></tr>{look}</table>" if look else ''}
{f"<h2>Not present or not seen</h2><p class='p'>{E(', '.join(missing[:40]))}{' …' if len(missing) > 40 else ''}</p>" if missing else ''}
<p class='note'>Behaviour ratings (0 to 100) come from what the camera sees: facing the front, phone, head on the desk,
talking, raised hands; writing and standing at the board never count against anyone. {'Notes: ' + ('written by Claude' if r['notes_engine'] and r['notes_engine'] != 'offline' else 'offline, from the transcript') + ' of the class sound. ' if n else ''}Generated {datetime.now().strftime('%d %B %Y, %H:%M')} by Smart Classroom.</p>"""
    return _page(f"Class report · {cs.title or cs.id}", body)


# ------------------------------------------------------------------ PDF
def render_pdf(page_html: str) -> bytes:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        try:
            pg = b.new_page()
            pg.set_content(page_html, wait_until="networkidle", timeout=20000)
            return pg.pdf(format="A4", print_background=True, display_header_footer=True,
                          header_template="<span></span>",
                          footer_template="<div style='font-size:7.5pt;color:#8A9099;width:100%;text-align:right;padding:0 16mm'>"
                                          "<span class='pageNumber'></span> / <span class='totalPages'></span></div>",
                          margin={"top": "16mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
        finally:
            b.close()


def pdf_response(page_html: str, name: str):
    from fastapi.responses import Response
    return Response(render_pdf(page_html), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})
