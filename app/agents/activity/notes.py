"""Lesson notes from the classroom microphone: transcript, teacher notes, key ideas and a class report.

1. Sound: the lesson's sound-only recording (recordings/class_<id>/*.m4a), or the sound of the lesson's video file.
2. Transcript: Whisper large-v3-turbo on this computer (mlx-whisper on Apple silicon, faster-whisper elsewhere).
   Russian and English come out well; Tajik is weaker. The cameras' microphones are 8 kHz telephone quality.
3. Notes: with Claude credentials (SC_ANTHROPIC_API_KEY, ANTHROPIC_API_KEY or an `ant auth login` sign-in) Claude
   writes the summary, key ideas, teacher notes, questions and homework in the lesson's language. Without them, an
   offline version picks the most informative sentences and words, clearly labelled as such.
4. Report: attendance + behaviour ratings + how long the teacher spoke + the notes.

Runs in one background thread, one lesson at a time, so a 90-minute lesson never slows a running exam much.
"""
from __future__ import annotations

import json
import logging
import queue
import re
import subprocess
import tempfile
import threading
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

MODEL_DIR_NAME = "whisper-large-v3-turbo"
CLAUDE_MODEL = "claude-opus-5-5"
LANGS = {"auto": None, "tg": "tg", "ru": "ru", "en": "en", "uz": "uz"}


# ------------------------------------------------------------------ sound
def lesson_audio_files(session_id: int) -> list[Path]:
    from app.proctor.recording import exam_dir
    d = exam_dir(session_id, "class")
    return sorted(p for p in d.glob("*.m4a") if p.stat().st_size > 4096) if d.exists() else []


def to_wav(sources: list[Path], out: Path) -> float:
    """Join the pieces into one 16 kHz mono WAV for Whisper; returns its length in seconds."""
    if not sources:
        raise ValueError("no sound recorded for this lesson")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as lst:
        for p in sources:
            lst.write(f"file '{p.resolve()}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst.name,
                    "-vn", "-ac", "1", "-ar", "16000", "-af", "loudnorm=I=-20:TP=-2", str(out)], check=True, timeout=1800)
    Path(lst.name).unlink(missing_ok=True)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                         capture_output=True, text=True).stdout.strip()
    return float(dur or 0)


# ------------------------------------------------------------------ transcript
def transcribe(wav: Path, language: str | None, model_dir: Path) -> tuple[list[dict], str]:
    """[{start, end, text}], detected language."""
    try:
        import mlx_whisper
        res = mlx_whisper.transcribe(str(wav), path_or_hf_repo=str(model_dir), language=language,
                                     condition_on_previous_text=False, verbose=None)
        # Whisper imagines words in room noise ("!", "Long Beach" from an empty room 403): drop pieces it rates as
        # probably not speech, or very unsure, and pieces without a real word
        segs = [{"start": round(s["start"], 1), "end": round(s["end"], 1), "text": s["text"].strip()}
                for s in res.get("segments", []) if s.get("text", "").strip()
                and not (s.get("no_speech_prob", 0) > 0.5 and s.get("avg_logprob", 0) < -0.5)
                and s.get("avg_logprob", 0) > -1.0 and re.search(r"[^\W\d_]{2,}", s["text"])]
        return _drop_repeats(segs), res.get("language") or (language or "")
    except ImportError:
        from faster_whisper import WhisperModel  # GPU server
        m = WhisperModel("large-v3-turbo", device="auto", compute_type="auto")
        it, info = m.transcribe(str(wav), language=language, vad_filter=True, condition_on_previous_text=False)
        segs = [{"start": round(s.start, 1), "end": round(s.end, 1), "text": s.text.strip()} for s in it if s.text.strip()]
        return _drop_repeats(segs), info.language


def _drop_repeats(segs: list[dict]) -> list[dict]:
    """Whisper repeats one phrase over silence or noise ("Субтитры…", "Thank you."): drop a phrase seen 3+ times
    in a row and the stock phrases it invents for silence."""
    stock = re.compile(r"(субтитр|продолжение следует|thank you for watching|подписывайтесь|редактор субтитров)", re.I)
    out, run = [], 0
    for s in segs:
        if stock.search(s["text"]):
            continue
        if out and s["text"].lower() == out[-1]["text"].lower():
            run += 1
            if run >= 2:
                continue
        else:
            run = 0
        out.append(s)
    return out


def speech_stats(segs: list[dict], audio_s: float) -> dict:
    speech = sum(max(0.0, s["end"] - s["start"]) for s in segs)
    return {"audio_min": round(audio_s / 60, 1), "speech_min": round(speech / 60, 1),
            "speech_share": round(speech / audio_s, 2) if audio_s else None, "segments": len(segs),
            "words": sum(len(s["text"].split()) for s in segs)}


# ------------------------------------------------------------------ notes
NOTES_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["summary", "key_ideas", "teacher_notes", "questions_asked", "homework", "topics"],
    "properties": {
        "summary": {"type": "string"},
        "key_ideas": {"type": "array", "items": {"type": "string"}},
        "teacher_notes": {"type": "array", "items": {"type": "string"}},
        "questions_asked": {"type": "array", "items": {"type": "string"}},
        "homework": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
    },
}

PROMPT = """You make notes from the transcript of a school or university lesson recorded by a classroom microphone.
The microphone is far from the teacher, so the transcript has errors, missing words and noise; Tajik speech is
transcribed least reliably. Use only what the transcript supports; never invent content, names or numbers.

Write in the main language of the lesson ({language}). Return JSON with:
- summary: 3-5 sentences on what the lesson covered and how it went
- key_ideas: the main ideas and facts taught, one short line each (at most 8)
- teacher_notes: notes a student could study from, in lesson order (at most 12 lines)
- questions_asked: questions the teacher or students asked (at most 8)
- homework: the homework or tasks set, or "" if none was given
- topics: 2-6 short topic names

Transcript (minutes:seconds):
{transcript}"""


def _fmt(segs: list[dict], limit_chars: int = 400_000) -> str:
    lines = [f"[{int(s['start'] // 60):02d}:{int(s['start'] % 60):02d}] {s['text']}" for s in segs]
    text = "\n".join(lines)
    return text[:limit_chars]


def claude_notes(segs: list[dict], language: str, api_key: str | None = None) -> dict:
    """Claude Opus 5.5 notes. Raises if no credentials or the call fails (the caller falls back to offline notes)."""
    import anthropic
    client = anthropic.Anthropic(api_key=api_key, timeout=300.0, max_retries=1) if api_key else \
        anthropic.Anthropic(timeout=300.0, max_retries=1)
    resp = client.beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # a declined request is re-run on a fallback model inside the same call
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": NOTES_SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(language=language or "as spoken", transcript=_fmt(segs))}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude declined to make notes for this transcript")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return json.loads(text)


STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня
еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто
этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при
наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою
этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между это вот так
ва дар бо аз ба ки ин он як ҳам барои то мо шумо ман ту вай онҳо мебошад аст буд нест ҳа не чӣ чи кадом агар лекин аммо ё
ҳамин ҳар баъд пеш боз дигар худ мисли бояд метавонад кунед кун шуд шавад мекунем мекунад
плюс минус равно равен равна имеет имеют можно нужно давайте здравствуйте ребята правильно сегодня
the a an and or of to in on at for is are was were be been it this that with as by from we you they i he she not
do does did so if then there here what which who how can will just about into than them our your their""".split())


def offline_notes(segs: list[dict]) -> dict:
    """No AI model: the most informative sentences (frequent content words) and the top words, in lesson order."""
    words = [w for s in segs for w in re.findall(r"[^\W\d_]{4,}", s["text"].lower()) if w not in STOP]
    freq = Counter(words)
    top = [w for w, _ in freq.most_common(10)]
    scored = []
    for i, s in enumerate(segs):
        ws = [w for w in re.findall(r"[^\W\d_]{4,}", s["text"].lower()) if w not in STOP]
        if len(s["text"].split()) < 5:
            continue
        scored.append((sum(freq[w] for w in set(ws)) / (len(set(ws)) ** 0.5 or 1), i))
    best = sorted(i for _, i in sorted(scored, reverse=True)[:10])
    questions = [s["text"] for s in segs if s["text"].rstrip().endswith("?")][:8]
    return {"summary": "", "key_ideas": [segs[i]["text"] for i in best[:6]], "teacher_notes": [segs[i]["text"] for i in best],
            "questions_asked": questions, "homework": "", "topics": top[:6]}


# ------------------------------------------------------------------ the job
class NotesWorker:
    """One background thread; lessons queue up and are handled one at a time."""

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._started = False
        self._lock = threading.Lock()

    def submit(self, session_id: int, language: str = "auto") -> None:
        from app.db import new_session
        from app.models import LessonNotes, utcnow
        db = new_session()
        try:
            n = db.query(LessonNotes).filter_by(session_id=session_id).first() or LessonNotes(session_id=session_id)
            n.status, n.error, n.language, n.updated_at = "queued", None, language, utcnow()
            db.add(n); db.commit()
        finally:
            db.close()
        with self._lock:
            if not self._started:
                threading.Thread(target=self._run, name="lesson-notes", daemon=True).start()
                self._started = True
        self._q.put((session_id, language))

    def _run(self) -> None:
        while True:
            sid, lang = self._q.get()
            try:
                build_notes(sid, lang)
            except Exception:
                log.exception("lesson notes failed for session %s", sid)


WORKER = NotesWorker()


def build_notes(session_id: int, language: str = "auto") -> None:
    from app.config import get_settings
    from app.db import new_session
    from app.models import ClassSession, LessonNotes, utcnow
    s = get_settings()
    db = new_session()
    n = db.query(LessonNotes).filter_by(session_id=session_id).first()
    if n is None:
        n = LessonNotes(session_id=session_id, language=language); db.add(n)

    def status(st: str, **kw) -> None:
        n.status, n.updated_at = st, utcnow()
        for k, v in kw.items():
            setattr(n, k, v)
        db.commit()

    try:
        cs = db.get(ClassSession, session_id)
        sources = lesson_audio_files(session_id)
        if not sources and cs is not None and cs.video_path and Path(cs.video_path).exists():
            sources = [Path(cs.video_path)]
        status("transcribing")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "lesson.wav"
            audio_s = to_wav(sources, wav)
            segs, detected = transcribe(wav, LANGS.get(language), s.model_dir / MODEL_DIR_NAME)
        stats = speech_stats(segs, audio_s)
        status("writing notes", transcript=json.dumps(segs, ensure_ascii=False), stats=json.dumps(stats),
               detected_language=detected)
        if not segs:
            status("done", notes=json.dumps(offline_notes([])), engine="none",
                   error="No speech was heard in the recording (microphone too far, or a silent lesson).")
            return
        try:
            notes, engine = claude_notes(segs, detected, s.anthropic_api_key or None), CLAUDE_MODEL
        except Exception as exc:  # no credentials, no network, or a failed call: offline notes, and say why
            log.info("lesson %s: offline notes (%s)", session_id, type(exc).__name__)
            notes, engine = offline_notes(segs), "offline"
            n.error = ("Offline notes: add a Claude API key for written notes and key ideas."
                       if "auth" in type(exc).__name__.lower() or "api_key" in str(exc).lower() or "credential" in str(exc).lower()
                       else f"Offline notes: the Claude call failed ({type(exc).__name__}).")
        status("done", notes=json.dumps(notes, ensure_ascii=False), engine=engine)
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    finally:
        db.close()


def lesson_report(db, session_id: int) -> dict:
    """The brief report: attendance, behaviour ratings, teacher speech, notes."""
    from sqlalchemy import select
    from app.attendance.service import session_summary
    from app.models import ActivityRun, ClassSession, LessonNotes
    cs = db.get(ClassSession, session_id)
    att = session_summary(db, cs)
    counts = att.get("counts") or {}
    run = db.scalars(select(ActivityRun).where(ActivityRun.session_id == session_id).order_by(ActivityRun.id.desc())).first()
    ratings = json.loads(run.ratings) if run and run.ratings else []
    rated = [r for r in ratings if r.get("score") is not None]
    levels = Counter(r["level"] for r in rated)
    n = db.query(LessonNotes).filter_by(session_id=session_id).first()
    notes = json.loads(n.notes) if n and n.notes else None
    stats = json.loads(n.stats) if n and n.stats else None
    return {
        "session_id": session_id, "title": cs.title,
        "attendance": {"present": counts.get("present", 0), "absent": counts.get("absent", 0),
                       "excused": counts.get("excused", 0), "not_seen": counts.get("not_recognized", 0) + counts.get("needs_review", 0),
                       "enrolled": sum(counts.values()) if counts else 0},
        "behaviour": {"rated": len(rated), "average": round(sum(r["score"] for r in rated) / len(rated)) if rated else None,
                      "good": levels.get("good", 0), "fair": levels.get("fair", 0), "needs_attention": levels.get("needs attention", 0),
                      "lowest": [{"name": r["name"], "score": r["score"], "level": r["level"]} for r in rated[:3]]},
        "speech": stats,
        "notes": notes,
        "notes_status": n.status if n else "none",
        "notes_engine": n.engine if n else None,
        "notes_error": n.error if n else None,
        "language": n.detected_language if n else None,
        "transcript": json.loads(n.transcript) if n and n.transcript else [],
        "audio": [p.name for p in lesson_audio_files(session_id)],
    }
