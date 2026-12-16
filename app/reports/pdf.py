"""Formal one-page PDF reports for the administration, in English, Russian or Tajik.

Three reports: an exam, a class (lesson) and a week of classes grouped by faculty, year and group.
Plain document style: white page, dark ink, key figures, one formal sentence, short tables.
Rendered by headless Chromium (Playwright). PT Sans covers the Tajik letters (ғ ӣ қ ӯ ҳ ҷ).
"""
from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

E = html.escape
MENTOR_NOTE = "This person is the mentor"
LANGS = ("en", "ru", "tg")
LANG_NAMES = {"en": "English", "ru": "Русский", "tg": "Тоҷикӣ"}

T = {
    "en": {
        "generated": "Generated {d}. Smart Classroom.", "min": "min", "of": "of",
        "exam.label": "Exam report", "exam.paper": "Written exam", "exam.lab": "Computer exam", "exam.mentor": "Invigilator",
        "exam.seen": "Students observed", "exam.raised": "Events recorded", "exam.confirmed": "Confirmed by the invigilator",
        "exam.flagged": "Students with events",
        "exam.v_conf": "Confirmed by the invigilator: {n} event(s) concerning {k} student(s): {names}.",
        "exam.v_none": "The invigilator confirmed no events.", "exam.v_pending": " Awaiting review: {n}.",
        "exam.h_students": "Students with events", "exam.h_confirmed": "Confirmed events",
        "col.student": "Student", "col.level": "Level", "col.score": "Score", "col.reasons": "Main reasons",
        "col.confirmed": "Confirmed", "col.time": "Time", "col.event": "Event",
        "exam.note": "Events are recorded automatically. Only events confirmed by the invigilator may serve as grounds for a decision. Score 0–100: higher means more to review.",
        "class.label": "Class report", "class.present": "Present", "class.attendance": "Attendance",
        "class.behaviour": "Average behaviour", "class.speech": "Teacher's speech",
        "class.v_att": "Present: {p} of {n} ({pct}%).", "class.v_beh": " Behaviour: good {g}, satisfactory {f}, requires attention {a}.",
        "class.v_none": "No attendance data for this class.",
        "class.h_topics": "Main topics", "class.h_homework": "Homework", "class.h_absent": "Absent",
        "class.h_attention": "Require attention",
        "class.note": "Attendance is recorded by face recognition; behaviour is assessed automatically from video (0–100). Topics are given in the language of instruction.",
        "week.label": "Weekly report on classes", "week.title": "Week of {a} – {b}", "week.all": "All faculties",
        "week.held": "Classes held", "week.att": "Average attendance", "week.beh": "Average behaviour", "week.groups": "Groups",
        "week.v": "Classes held: {n}. Average attendance: {a}. Groups with attendance below 75%: {k}.",
        "week.none": "No classes were held during this period.", "week.no_faculty": "Faculty not specified",
        "col.year": "Year", "col.group": "Group", "col.classes": "Classes", "col.att": "Attendance",
        "col.beh": "Behaviour", "col.attention": "Require attention",
        "week.note": "Attendance is recorded by face recognition; behaviour is assessed automatically from video (0–100). Groups below 75% attendance are marked in red.",
        "lvl.review": "Review", "lvl.watch": "Watch", "lvl.ok": "Normal",
        "lvl.needs attention": "Requires attention", "lvl.fair": "Satisfactory", "lvl.good": "Good",
    },
    "ru": {
        "generated": "Сформировано {d}. Smart Classroom.", "min": "мин", "of": "из",
        "exam.label": "Отчёт об экзамене", "exam.paper": "Письменный экзамен", "exam.lab": "Компьютерный экзамен", "exam.mentor": "Наблюдатель",
        "exam.seen": "Студентов в аудитории", "exam.raised": "Зафиксировано событий", "exam.confirmed": "Подтверждено наблюдателем",
        "exam.flagged": "Студентов с событиями",
        "exam.v_conf": "Наблюдатель подтвердил событий: {n}; студентов: {k} ({names}).",
        "exam.v_none": "Наблюдатель не подтвердил ни одного события.", "exam.v_pending": " Ожидают проверки: {n}.",
        "exam.h_students": "Студенты с событиями", "exam.h_confirmed": "Подтверждённые события",
        "col.student": "Студент", "col.level": "Уровень", "col.score": "Балл", "col.reasons": "Основные причины",
        "col.confirmed": "Подтверждено", "col.time": "Время", "col.event": "Событие",
        "exam.note": "События фиксируются автоматически. Основанием для решения могут служить только события, подтверждённые наблюдателем. Балл 0–100: чем выше, тем больше требуется проверки.",
        "class.label": "Отчёт о занятии", "class.present": "Присутствовали", "class.attendance": "Посещаемость",
        "class.behaviour": "Средняя оценка поведения", "class.speech": "Речь преподавателя",
        "class.v_att": "Присутствовали: {p} из {n} ({pct}%).", "class.v_beh": " Поведение: хорошо — {g}, удовлетворительно — {f}, требует внимания — {a}.",
        "class.v_none": "Данные о посещаемости отсутствуют.",
        "class.h_topics": "Основные темы", "class.h_homework": "Домашнее задание", "class.h_absent": "Отсутствовали",
        "class.h_attention": "Требуют внимания",
        "class.note": "Посещаемость определяется по распознаванию лиц; поведение оценивается автоматически по видео (0–100). Темы приводятся на языке занятия.",
        "week.label": "Еженедельный отчёт о занятиях", "week.title": "Неделя {a} – {b}", "week.all": "Все факультеты",
        "week.held": "Проведено занятий", "week.att": "Средняя посещаемость", "week.beh": "Средняя оценка поведения", "week.groups": "Групп",
        "week.v": "Проведено занятий: {n}. Средняя посещаемость: {a}. Групп с посещаемостью ниже 75%: {k}.",
        "week.none": "За этот период занятия не проводились.", "week.no_faculty": "Факультет не указан",
        "col.year": "Курс", "col.group": "Группа", "col.classes": "Занятий", "col.att": "Посещаемость",
        "col.beh": "Поведение", "col.attention": "Требуют внимания",
        "week.note": "Посещаемость определяется по распознаванию лиц; поведение оценивается автоматически по видео (0–100). Группы с посещаемостью ниже 75% выделены красным.",
        "lvl.review": "Требует проверки", "lvl.watch": "Внимание", "lvl.ok": "Норма",
        "lvl.needs attention": "Требует внимания", "lvl.fair": "Удовлетворительно", "lvl.good": "Хорошо",
    },
    "tg": {
        "generated": "Таҳия шуд {d}. Smart Classroom.", "min": "дақ", "of": "аз",
        "exam.label": "Ҳисобот дар бораи имтиҳон", "exam.paper": "Имтиҳони хаттӣ", "exam.lab": "Имтиҳони компютерӣ", "exam.mentor": "Нозир",
        "exam.seen": "Донишҷӯёни ҳозир", "exam.raised": "Ҳодисаҳои қайдшуда", "exam.confirmed": "Аз ҷониби нозир тасдиқшуда",
        "exam.flagged": "Донишҷӯён бо ҳодиса",
        "exam.v_conf": "Нозир ҳодисаҳоро тасдиқ кард: {n}; донишҷӯён: {k} ({names}).",
        "exam.v_none": "Нозир ягон ҳодисаро тасдиқ накард.", "exam.v_pending": " Дар интизори санҷиш: {n}.",
        "exam.h_students": "Донишҷӯён бо ҳодисаҳо", "exam.h_confirmed": "Ҳодисаҳои тасдиқшуда",
        "col.student": "Донишҷӯ", "col.level": "Сатҳ", "col.score": "Хол", "col.reasons": "Сабабҳои асосӣ",
        "col.confirmed": "Тасдиқшуда", "col.time": "Вақт", "col.event": "Ҳодиса",
        "exam.note": "Ҳодисаҳо ба таври худкор сабт мешаванд. Танҳо ҳодисаҳое, ки нозир тасдиқ кардааст, метавонанд асоси қарор бошанд. Хол 0–100: ҳар қадар баланд, ҳамон қадар санҷиши бештар лозим.",
        "class.label": "Ҳисобот дар бораи дарс", "class.present": "Ҳозир буданд", "class.attendance": "Давомот",
        "class.behaviour": "Баҳои миёнаи рафтор", "class.speech": "Нутқи омӯзгор",
        "class.v_att": "Ҳозир буданд: {p} аз {n} ({pct}%).", "class.v_beh": " Рафтор: хуб — {g}, қаноатбахш — {f}, диққат талаб мекунад — {a}.",
        "class.v_none": "Маълумот дар бораи давомот мавҷуд нест.",
        "class.h_topics": "Мавзӯъҳои асосӣ", "class.h_homework": "Вазифаи хонагӣ", "class.h_absent": "Ғоибон",
        "class.h_attention": "Диққат талаб мекунанд",
        "class.note": "Давомот тавассути шинохтани чеҳра муайян мешавад; рафтор ба таври худкор аз рӯи видео баҳо дода мешавад (0–100). Мавзӯъҳо бо забони дарс оварда шудаанд.",
        "week.label": "Ҳисоботи ҳафтаина дар бораи дарсҳо", "week.title": "Ҳафтаи {a} – {b}", "week.all": "Ҳамаи факултетҳо",
        "week.held": "Дарсҳои гузаронидашуда", "week.att": "Давомоти миёна", "week.beh": "Баҳои миёнаи рафтор", "week.groups": "Гурӯҳҳо",
        "week.v": "Дарсҳои гузаронидашуда: {n}. Давомоти миёна: {a}. Гурӯҳҳо бо давомоти камтар аз 75%: {k}.",
        "week.none": "Дар ин давра дарс гузаронида нашудааст.", "week.no_faculty": "Факултет муайян нашудааст",
        "col.year": "Курс", "col.group": "Гурӯҳ", "col.classes": "Дарсҳо", "col.att": "Давомот",
        "col.beh": "Рафтор", "col.attention": "Диққат талаб мекунанд",
        "week.note": "Давомот тавассути шинохтани чеҳра муайян мешавад; рафтор ба таври худкор аз рӯи видео баҳо дода мешавад (0–100). Гурӯҳҳо бо давомоти камтар аз 75% бо ранги сурх қайд шудаанд.",
        "lvl.review": "Санҷиш лозим", "lvl.watch": "Диққат", "lvl.ok": "Мӯътадил",
        "lvl.needs attention": "Диққат талаб мекунад", "lvl.fair": "Қаноатбахш", "lvl.good": "Хуб",
    },
}
EVENTS = {
    "ru": {"phone_photo": "Фотографирование экрана или листа", "phone_held": "Телефон у студента", "photo_pose": "Руки подняты как для съёмки",
           "hands_hidden": "Руки под столом, взгляд вниз", "head_down_still": "Голова низко опущена", "talking": "Разговор с соседом",
           "stood_up": "Встал во время экзамена", "head_hands": "Голова опущена, руки у головы", "one_hand_hidden": "Одна рука под столом",
           "unnatural_pose": "Неестественная поза", "phone_visible": "Телефон в поле зрения", "gaze_aside_down": "Взгляд на работу соседа",
           "gaze_aside": "Долгий взгляд в сторону", "gaze_repeated": "Повторные взгляды в сторону", "looking_behind": "Взгляд назад",
           "extra_person": "Лишний человек в аудитории", "restricted_zone": "Человек в запретной зоне", "left_seat": "Отсутствие на месте",
           "laptop_visible": "Ноутбук перед студентом", "book_visible": "Книга или записи на столе", "calculator_visible": "Калькулятор на столе", "unknown_person": "Лицо не из списка",
           "repeated_head_turns": "Частые повороты головы", "close_interaction": "Соседи повёрнуты друг к другу"},
    "tg": {"phone_photo": "Аксбардории экран ё варақ", "phone_held": "Телефон дар дасти донишҷӯ", "photo_pose": "Дастҳо барои аксбардорӣ боло",
           "hands_hidden": "Дастҳо зери миз, нигоҳ ба поён", "head_down_still": "Сар хеле поён", "talking": "Гуфтугӯ бо ҳамсоя",
           "stood_up": "Ҳангоми имтиҳон аз ҷой хест", "head_hands": "Сар поён, дастҳо назди сар", "one_hand_hidden": "Як даст зери миз",
           "unnatural_pose": "Ҳолати ғайритабиӣ", "phone_visible": "Телефон намоён", "gaze_aside_down": "Нигоҳ ба кори ҳамсоя",
           "gaze_aside": "Нигоҳи дароз ба паҳлӯ", "gaze_repeated": "Нигоҳҳои такрорӣ ба паҳлӯ", "looking_behind": "Нигоҳ ба қафо",
           "extra_person": "Шахси иловагӣ дар синф", "restricted_zone": "Шахс дар минтақаи манъшуда", "left_seat": "Набудан дар ҷой",
           "laptop_visible": "Ноутбук дар назди донишҷӯ", "book_visible": "Китоб ё қайдҳо дар миз", "calculator_visible": "Калкулятор дар миз", "unknown_person": "Чеҳра аз рӯйхат нест",
           "repeated_head_turns": "Гардишҳои зиёди сар", "close_interaction": "Ҳамсояҳо рӯ ба рӯи ҳам"},
}

CSS = """
@page { size: A4; margin: 18mm; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'PT Sans', 'Helvetica Neue', Arial, sans-serif; color: #1B1F24; font-size: 10pt; line-height: 1.42; }
.top { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1.5px solid #1B1F24; padding-bottom: 2mm; }
.label { font-size: 9.5pt; font-weight: 700; margin: 0; }
.org { color: #5B616B; font-size: 8.5pt; }
h1 { font-size: 16pt; font-weight: 700; line-height: 1.2; margin: 4mm 0 1mm; }
.meta { color: #5B616B; margin: 0; }
.figs { display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid #D9DCE1; margin: 5mm 0 4mm; }
.fig { padding: 0 4mm 3mm 0; }
.fig + .fig { border-left: 1px solid #E6E8EC; padding-left: 4mm; }
.fig .v { font-size: 16pt; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.15; }
.fig .v small { font-size: 9pt; font-weight: 400; color: #5B616B; }
.fig .k { color: #5B616B; font-size: 8.5pt; margin-top: .5mm; }
.verdict { margin: 0 0 1mm; max-width: 170mm; }
h2 { font-size: 10pt; font-weight: 700; margin: 6mm 0 1.5mm; }
table { width: 100%; border-collapse: collapse; font-size: 9pt; }
th { text-align: left; color: #5B616B; font-weight: 400; border-bottom: 1px solid #C9CDD3; padding: 1.2mm 3mm 1.2mm 0; }
td { border-bottom: 1px solid #ECEEF1; padding: 1.5mm 3mm 1.5mm 0; vertical-align: top; }
tr.low td { color: #B42318; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.t { color: #5B616B; white-space: nowrap; font-variant-numeric: tabular-nums; }
.dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: 5px; vertical-align: 1px; }
ul { margin: 0; padding-left: 4.5mm; } li { margin: 0 0 1mm; }
.p { margin: 0; max-width: 170mm; }
.fine { color: #5B616B; font-size: 8pt; margin-top: 5mm; }
.note { color: #8A9099; font-size: 7.5pt; margin-top: 6mm; border-top: 1px solid #ECEEF1; padding-top: 2mm; }
"""
LEVEL_COLOR = {"review": "#C6362F", "watch": "#B7791F", "ok": "#2F855A", "needs attention": "#C6362F", "fair": "#B7791F", "good": "#2F855A"}


def report_language(db) -> str:
    from app.models import AppSetting
    s = db.get(AppSetting, "report_language")
    return s.value if s and s.value in LANGS else "ru"


def lang_or_default(db, lang: str | None) -> str:
    return lang if lang in LANGS else report_language(db)


def _page(title: str, label: str, body: str, lang: str) -> str:
    t = T[lang]
    return (f"<!doctype html><html lang='{lang}'><head><meta charset='utf-8'><title>{E(title)}</title>"
            f"<style>{CSS}</style></head><body><div class='top'><p class='label'>{E(label)}</p>"
            f"<span class='org'>Smart Classroom</span></div>{body}"
            f"<p class='note'>{E(t['generated'].format(d=datetime.now().strftime('%d.%m.%Y %H:%M')))}</p></body></html>")


def _local(dt) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone()


def _figs(items) -> str:
    return "<div class='figs'>" + "".join(f"<div class='fig'><div class='v'>{v}</div><div class='k'>{E(k)}</div></div>"
                                          for v, k in items) + "</div>"


def _lvl(level: str, lang: str) -> str:
    return f"<span class='dot' style='background:{LEVEL_COLOR.get(level, '#8A9099')}'></span>{E(T[lang].get('lvl.' + level, level))}"


def _mmss(s) -> str:
    s = int(s or 0)
    return f"{s // 60:02d}:{s % 60:02d}"


def _pct(a: int, b: int) -> int | None:
    return round(100 * a / b) if b else None


# ------------------------------------------------------------------ exam
def exam_report_html(db, exam_id: int, lang: str = "en") -> str:
    from sqlalchemy import select
    from app.agents.exam.service import ALERT_LABELS
    from app.models import Classroom, ExamAlert, ExamParticipant, ExamSession
    t = T[lang]
    ex = db.get(ExamSession, exam_id)
    room = db.get(Classroom, ex.classroom_id)
    alerts = list(db.scalars(select(ExamAlert).where(ExamAlert.exam_id == exam_id).order_by(ExamAlert.video_time_s)))
    mentor = {a.person_label for a in alerts if a.review_comment == MENTOR_NOTE}  # picked as the mentor: not a student
    alerts = [a for a in alerts if a.review_comment != MENTOR_NOTE]
    parts = [p for p in db.scalars(select(ExamParticipant).where(ExamParticipant.exam_id == exam_id)) if p.label not in mentor]
    try:
        policy = (json.loads(ex.rules or "{}").get("policy") or {})
    except (ValueError, AttributeError):
        policy = {}
    kind = t["exam.lab"] if policy.get("exam_type") == "pc_lab" else t["exam.paper"]
    start, end = _local(ex.monitoring_started_at), _local(ex.monitoring_ended_at)
    mins = round((end - start).total_seconds() / 60) if start and end else None
    label = lambda a: EVENTS.get(lang, {}).get(a.type) or ALERT_LABELS.get(a.type, a.type.replace("_", " ").capitalize())  # noqa: E731
    status = lambda a: getattr(a.status, "value", a.status)  # noqa: E731
    confirmed = [a for a in alerts if status(a) in ("event_confirmed", "escalated")]
    pending = [a for a in alerts if status(a) == "pending"]
    who = lambda a: a.person_label or f"#{a.track_id}"  # noqa: E731

    by_person = defaultdict(list)
    for a in alerts:
        by_person[a.student_id or who(a)].append(a)
    rows = []
    for p in sorted(parts, key=lambda p: -(p.score or 0)):
        evs = by_person.get(p.student_id or p.label, [])
        if not evs:
            continue
        reasons = [r for r, _ in Counter(label(a) for a in evs).most_common(2)]
        conf = sum(status(a) in ("event_confirmed", "escalated") for a in evs)
        rows.append(f"<tr><td>{E(p.label)}</td><td>{_lvl(p.level, lang)}</td><td class='num'>{round(p.score or 0)}</td>"
                    f"<td>{E('; '.join(reasons))}</td><td class='num'>{conf} / {len(evs)}</td></tr>")
    if confirmed:
        names = sorted({who(a) for a in confirmed})
        verdict = t["exam.v_conf"].format(n=len(confirmed), k=len(names), names=", ".join(names))
    else:
        verdict = t["exam.v_none"]
    if pending:
        verdict += t["exam.v_pending"].format(n=len(pending))
    conf_rows = "".join(f"<tr><td class='t'>{_mmss(a.video_time_s)}</td><td>{E(who(a))}</td><td>{E(label(a))}</td></tr>"
                        for a in confirmed[:10])
    when = ""
    if start:
        when = f" · {start.strftime('%d.%m.%Y %H:%M')}" + (f"–{end.strftime('%H:%M')}" if end else "") + (f" ({mins} {t['min']})" if mins else "")
    students_tbl = (f"<h2>{E(t['exam.h_students'])}</h2><table><tr><th>{t['col.student']}</th><th>{t['col.level']}</th>"
                    f"<th class='num'>{t['col.score']}</th><th>{t['col.reasons']}</th><th class='num'>{t['col.confirmed']}</th></tr>"
                    f"{''.join(rows[:8])}</table>") if rows else ""
    conf_tbl = (f"<h2>{E(t['exam.h_confirmed'])}</h2><table><tr><th style='width:16mm'>{t['col.time']}</th><th>{t['col.student']}</th>"
                f"<th>{t['col.event']}</th></tr>{conf_rows}</table>") if conf_rows else ""
    body = (f"<h1>{E(ex.exam_code)}</h1>"
            f"<p class='meta'>{E(room.name if room else '')} · {E(kind)} · {E(t['exam.mentor'])}: {E(ex.supervisor_name or '')}{when}</p>"
            + _figs([(str(len(parts)), t["exam.seen"]), (str(len(alerts)), t["exam.raised"]),
                     (str(len(confirmed)), t["exam.confirmed"]), (str(len(rows)), t["exam.flagged"])])
            + f"<p class='verdict'>{E(verdict)}</p>{students_tbl}{conf_tbl}<p class='fine'>{E(t['exam.note'])}</p>")
    return _page(f"{t['exam.label']} · {ex.exam_code}", t["exam.label"], body, lang)


# ------------------------------------------------------------------ class
def _class_numbers(db, session_id: int) -> dict:
    """Attendance and behaviour of one class, shared by the class and the weekly report."""
    from app.agents.activity.notes import lesson_report
    r = lesson_report(db, session_id)
    return {"att": r["attendance"], "beh": r["behaviour"], "speech": r["speech"], "notes": r["notes"] or {}}


def _group_line(course) -> str:
    if course is None:
        return ""
    return " · ".join(v for v in (course.faculty, f"{course.year}" if course.year else None, course.group_name) if v)


def class_report_html(db, session_id: int, lang: str = "en") -> str:
    from app.attendance.service import session_summary
    from app.models import ClassSession, Classroom, Course
    t = T[lang]
    cs = db.get(ClassSession, session_id)
    course, room = db.get(Course, cs.course_id), db.get(Classroom, cs.classroom_id)
    x = _class_numbers(db, session_id)
    att, b, sp, n = x["att"], x["beh"], x["speech"], x["notes"]
    absent = [s["full_name"] for s in session_summary(db, cs).get("students", [])
              if s.get("state") in ("absent", "not_recognized", "needs_review")]
    pct = _pct(att["present"], att["enrolled"])
    when = _local(cs.scheduled_start or cs.attendance_started_at)
    verdict = t["class.v_att"].format(p=att["present"], n=att["enrolled"], pct=pct) if att["enrolled"] else t["class.v_none"]
    if b["rated"]:
        verdict += t["class.v_beh"].format(g=b["good"], f=b["fair"], a=b["needs_attention"])
    group = _group_line(course)
    topics = "".join(f"<li>{E(i)}</li>" for i in (n.get("key_ideas") or [])[:3])
    attention = [s["name"] for s in b["lowest"] if s["level"] == "needs attention"]
    meta = " · ".join(v for v in (course.code if course else "", group, room.name if room else "",
                                  when.strftime("%d.%m.%Y %H:%M") if when else "",
                                  cs.teacher_name or (course.teacher_name if course else "")) if v)
    body = (f"<h1>{E(course.name if course else '')}{' — ' + E(cs.title) if cs.title else ''}</h1><p class='meta'>{E(meta)}</p>"
            + _figs([(f"{att['present']}<small> {t['of']} {att['enrolled']}</small>" if att["enrolled"] else "–", t["class.present"]),
                     (f"{pct}%" if pct is not None else "–", t["class.attendance"]),
                     (f"{b['average']}<small> / 100</small>" if b["average"] is not None else "–", t["class.behaviour"]),
                     (f"{sp['speech_min']}<small> {t['min']}</small>" if sp and sp.get("speech_min") is not None else "–", t["class.speech"])])
            + f"<p class='verdict'>{E(verdict)}</p>"
            + (f"<h2>{E(t['class.h_topics'])}</h2><ul>{topics}</ul>" if topics else "")
            + (f"<h2>{E(t['class.h_homework'])}</h2><p class='p'>{E(n['homework'])}</p>" if n.get("homework") else "")
            + (f"<h2>{E(t['class.h_attention'])}</h2><p class='p'>{E(', '.join(attention))}</p>" if attention else "")
            + (f"<h2>{E(t['class.h_absent'])} ({len(absent)})</h2><p class='p'>{E(', '.join(absent[:40]))}{' …' if len(absent) > 40 else ''}</p>" if absent else "")
            + f"<p class='fine'>{E(t['class.note'])}</p>")
    return _page(f"{t['class.label']} · {cs.title or cs.id}", t["class.label"], body, lang)


# ------------------------------------------------------------------ week
def week_bounds(day: date) -> tuple[date, date]:
    start = day - timedelta(days=day.weekday())
    return start, start + timedelta(days=6)


def weekly_data(db, day: date, faculty: str | None = None) -> dict:
    """Classes of the week (Monday to Sunday) grouped by faculty, year and group."""
    from sqlalchemy import func, select
    from app.models import ClassSession, Course
    a, b = week_bounds(day)
    lo = datetime.combine(a, datetime.min.time()).astimezone().astimezone(timezone.utc).replace(tzinfo=None)
    hi = lo + timedelta(days=7)
    when = func.coalesce(ClassSession.scheduled_start, ClassSession.attendance_started_at)  # older classes have no start time
    sessions = list(db.scalars(select(ClassSession).where(when >= lo, when < hi)))
    groups: dict[tuple, dict] = {}
    for cs in sessions:
        c = db.get(Course, cs.course_id)
        if c is None or (faculty and (c.faculty or "") != faculty):
            continue
        x = _class_numbers(db, cs.id)
        if not x["att"]["present"] and not x["beh"]["rated"]:
            continue  # nothing was measured: a test or an empty session
        key = (c.faculty or "", c.year or 0, c.group_name or c.code)
        g = groups.setdefault(key, {"faculty": key[0], "year": key[1], "group": key[2], "classes": 0, "present": 0,
                                    "enrolled": 0, "beh": [], "attention": 0})
        g["classes"] += 1
        g["present"] += x["att"]["present"]
        g["enrolled"] += x["att"]["enrolled"]
        if x["beh"]["average"] is not None:
            g["beh"].append(x["beh"]["average"])
        g["attention"] += x["beh"]["needs_attention"]
    rows = []
    for g in sorted(groups.values(), key=lambda g: (g["faculty"] == "", g["faculty"], g["year"] or 99, g["group"])):
        g["attendance"] = _pct(g["present"], g["enrolled"])
        g["behaviour"] = round(sum(g["beh"]) / len(g["beh"])) if g["beh"] else None
        del g["beh"]
        rows.append(g)
    present, enrolled = sum(g["present"] for g in rows), sum(g["enrolled"] for g in rows)
    behs = [g["behaviour"] for g in rows if g["behaviour"] is not None]
    return {"week_start": a.isoformat(), "week_end": b.isoformat(), "faculty": faculty,
            "classes": sum(g["classes"] for g in rows), "attendance": _pct(present, enrolled),
            "behaviour": round(sum(behs) / len(behs)) if behs else None,
            "low_groups": sum(1 for g in rows if g["attendance"] is not None and g["attendance"] < 75), "groups": rows}


def weekly_report_html(db, day: date, lang: str = "en", faculty: str | None = None) -> str:
    t = T[lang]
    w = weekly_data(db, day, faculty)
    a, b = date.fromisoformat(w["week_start"]), date.fromisoformat(w["week_end"])
    title = t["week.title"].format(a=a.strftime("%d.%m"), b=b.strftime("%d.%m.%Y"))
    att = f"{w['attendance']}%" if w["attendance"] is not None else "–"
    head = f"<h1>{E(title)}</h1><p class='meta'>{E(faculty or t['week.all'])}</p>"
    if not w["classes"]:
        return _page(f"{t['week.label']} · {title}", t["week.label"], head + f"<p class='verdict' style='margin-top:6mm'>{E(t['week.none'])}</p>", lang)
    by_fac: dict[str, list] = defaultdict(list)
    for g in w["groups"]:
        by_fac[g["faculty"]].append(g)
    th = (f"<tr><th style='width:14mm'>{t['col.year']}</th><th>{t['col.group']}</th><th class='num'>{t['col.classes']}</th>"
          f"<th class='num'>{t['col.att']}</th><th class='num'>{t['col.beh']}</th><th class='num'>{t['col.attention']}</th></tr>")
    tables = []
    for fac, gs in by_fac.items():
        trs = []
        for g in gs:
            low = g["attendance"] is not None and g["attendance"] < 75
            trs.append(f"<tr class='{'low' if low else ''}'><td>{g['year'] or '–'}</td><td>{E(g['group'])}</td><td class='num'>{g['classes']}</td>"
                       f"<td class='num'>{str(g['attendance']) + '%' if g['attendance'] is not None else '–'}</td>"
                       f"<td class='num'>{g['behaviour'] if g['behaviour'] is not None else '–'}</td><td class='num'>{g['attention']}</td></tr>")
        tables.append(f"<h2>{E(fac or t['week.no_faculty'])}</h2><table>{th}{''.join(trs)}</table>")
    body = (head + _figs([(str(w["classes"]), t["week.held"]), (att, t["week.att"]),
                          (f"{w['behaviour']}<small> / 100</small>" if w["behaviour"] is not None else "–", t["week.beh"]),
                          (str(len(w["groups"])), t["week.groups"])])
            + f"<p class='verdict'>{E(t['week.v'].format(n=w['classes'], a=att, k=w['low_groups']))}</p>"
            + "".join(tables) + f"<p class='fine'>{E(t['week.note'])}</p>")
    return _page(f"{t['week.label']} · {title}", t["week.label"], body, lang)


# ------------------------------------------------------------------ PDF
def render_pdf(page_html: str) -> bytes:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        try:
            pg = b.new_page()
            pg.set_content(page_html, wait_until="load", timeout=20000)
            return pg.pdf(format="A4", print_background=True, display_header_footer=True,
                          header_template="<span></span>",
                          footer_template="<div style='font-family:\"PT Sans\",Arial,sans-serif;font-size:7.5pt;color:#8A9099;width:100%;text-align:right;padding:0 18mm'>"
                                          "<span class='pageNumber'></span> / <span class='totalPages'></span></div>",
                          margin={"top": "18mm", "bottom": "18mm", "left": "18mm", "right": "18mm"})
        finally:
            b.close()


def pdf_response(page_html: str, name: str):
    from fastapi.responses import HTMLResponse, Response
    try:
        data = render_pdf(page_html)
    except Exception:  # no headless Chromium on this server (lite image): print-ready page, browser saves PDF
        return HTMLResponse(page_html.replace("</body>", "<script>addEventListener('load',()=>print())</script></body>"))
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})
