"""What is allowed in an exam, per exam type. Edited on the Criteria page, stored in data/criteria.json.

Each criterion maps to the event types it switches on or off. 'allowed' criteria are never raised.
Some things a camera cannot see; they are listed honestly under NOT_DETECTED so nobody relies on them.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

PRESETS = {
    "paper": "Paper exam",
    "pc_lab": "Computer lab exam",
}

# id, title, detail, events it raises, severity, default allowed per preset
CATALOG: list[dict] = [
    {"id": "photo", "title": "Photographing the screen or paper", "detail": "A phone held up and pointed at a monitor, laptop or paper for about 1 s",
     "events": ["phone_photo", "photo_pose"], "severity": "critical", "allowed": {"paper": False, "pc_lab": False},
     "note": "Red flag. Also raised from the posture alone: both hands held up together in front for 2 s, even when the phone itself is hidden"},
    {"id": "head_down", "title": "Head far down and still", "detail": "Head held at least 20° lower than the student's own usual direction, or bowed far lower than the rest of the class with the face hidden, and not moving or writing for 10 s",
     "events": ["head_down_still"], "severity": "high", "allowed": {"paper": False, "pc_lab": False},
     "note": "How people read a phone in their lap. Writing moves the head; the student's own usual angle is learned first, so normal writing is not raised"},
    {"id": "head_hands", "title": "Head down, hands at the head", "detail": "Head down with a hand held still on the face for 8 s (whatever the other hand does), or both hands at the head for 10 s, or a clearly seen face covered for 15 s while sitting in place",
     "events": ["head_hands"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False},
     "note": "A phone is easily hidden in the hands like this, but thinking looks the same, so it is a 'check' signal. The second look then searches the hands for a phone"},
    {"id": "one_hand", "title": "One hand under the desk", "detail": "One hand kept out of sight below the desk for 20 s while looking down, the other on the desk",
     "events": ["one_hand_hidden"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False},
     "note": "A phone in the lap is often used with one hand. Some students rest a hand in the lap, so it is a 'check' signal"},
    {"id": "hidden_hands", "title": "Hands under the desk", "detail": "Both hands out of sight under the desk while looking down for 6 s or more: the usual way a phone is hidden",
     "events": ["hands_hidden"], "severity": "high", "allowed": {"paper": False, "pc_lab": False},
     "note": "A hand resting on the lap for a moment is normal; it takes 6 s with the head down"},
    {"id": "phone", "title": "Phone", "detail": "A phone in the hand, on the desk or in the lap for 2 s or more",
     "events": ["phone_visible", "phone_held"], "severity": "high", "allowed": {"paper": False, "pc_lab": False},
     "note": "A calculator can look like a phone. If calculators are allowed, dismiss those alerts as Not relevant"},
    {"id": "neighbour_work", "title": "Looking at a neighbour's work",
     "detail": "Head turned towards a neighbour's paper or screen for 4 s (3 s when also looking down)",
     "events": ["gaze_aside", "gaze_aside_down"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False}},
    {"id": "glances", "title": "Repeated glances to one side", "detail": "5 short looks to the same side within 90 s",
     "events": ["gaze_repeated"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False}},
    {"id": "behind", "title": "Looking behind", "detail": "Head turned to the back for 3 s or more",
     "events": ["looking_behind"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False}},
    {"id": "talking", "title": "Talking to a neighbour", "detail": "Mouth moving while turned to a neighbour, or two neighbours turned to each other, for 5 s",
     "events": ["close_interaction", "talking"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False}},
    {"id": "standing", "title": "Standing up", "detail": "A student who was sitting stands up for 3 s or more",
     "events": ["stood_up"], "severity": "high", "allowed": {"paper": False, "pc_lab": False},
     "note": "Nobody stands during an exam. The mentor walking around is not raised: only someone who sat in a seat first"},
    {"id": "posture", "title": "Unnatural position", "detail": "Leaning far towards a neighbour, or the body turned sideways, for 5 s or more",
     "events": ["unnatural_pose"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False},
     "note": "Measured against the student's own usual sitting position, learned in the first minute"},
    {"id": "laptop", "title": "Laptop or computer", "detail": "A laptop open in front of the student",
     "events": ["laptop_visible"], "severity": "watch", "allowed": {"paper": False, "pc_lab": True},
     "note": "In a computer lab the computer is the exam tool, so it is never raised"},
    {"id": "notes", "title": "Book or notes", "detail": "A book or notebook in front of the student for 5 s or more",
     "events": ["book_visible"], "severity": "watch", "allowed": {"paper": True, "pc_lab": False},
     "note": "In a paper exam the answer booklet itself can look like a book, so this is allowed there by default"},
    {"id": "calculator", "title": "Calculator", "detail": "A calculator on the desk or in the hands",
     "events": ["calculator_visible"], "severity": "watch", "allowed": {"paper": True, "pc_lab": True},
     "note": "Allowed by default (calculus and other maths exams). A calculator is never counted as a phone; switch this to Not allowed for exams without calculators"},
    {"id": "stranger", "title": "Someone not on the list", "detail": "A clearly seen face that matches nobody on the exam's student list",
     "events": ["unknown_person"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False},
     "note": "Needs student photos. Without them everyone is shown as Unknown and this never fires"},
    {"id": "extra_person", "title": "More people than expected", "detail": "Head count above the number set for the exam",
     "events": ["extra_person"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False}},
    {"id": "zone", "title": "Restricted area", "detail": "Someone standing in an area drawn for the exam, like the mentor's desk",
     "events": ["restricted_zone"], "severity": "watch", "allowed": {"paper": False, "pc_lab": False}},
    {"id": "left_seat", "title": "Away from the seat", "detail": "A recognised student out of view for 2 min or more",
     "events": ["left_seat"], "severity": "info", "allowed": {"paper": False, "pc_lab": False}},
]

ALWAYS_ALLOWED = [
    "Head down, writing on own paper or typing on own keyboard",
    "Looking at own screen or own paper, however long",
    "Looking up or into the distance to think",
    "Looking at the front, the board or the mentor",
    "A glance aside shorter than 4 s",
    "Drinking water, stretching, adjusting glasses or a scarf",
    "Face hidden by a low head or hair: shown as not measured, never as suspicious",
]

NOT_DETECTED = [
    {"title": "What is on the computer screen", "why": "The camera sees the room, not the screen. Use a locked exam browser (Safe Exam Browser) or screen monitoring for this"},
    {"title": "Earbuds and smartwatches", "why": "Too small for a ceiling camera at the back rows"},
    {"title": "Whispering without turning the head", "why": "There is no sound analysis"},
    {"title": "Notes written on the hand or sleeve", "why": "Too small to see reliably"},
]

_lock = threading.Lock()


def _path() -> Path:
    from app.config import get_settings
    return get_settings().data_dir / "criteria.json"


def load() -> dict[str, dict[str, bool]]:
    """{preset: {criterion_id: allowed}} with catalogue defaults filled in."""
    saved = {}
    p = _path()
    if p.exists():
        try:
            saved = json.loads(p.read_text())
        except (OSError, ValueError):
            saved = {}
    out = {}
    for preset in PRESETS:
        out[preset] = {c["id"]: bool(saved.get(preset, {}).get(c["id"], c["allowed"][preset])) for c in CATALOG}
    return out


def save(preset: str, allowed: dict[str, bool]) -> dict[str, dict[str, bool]]:
    if preset not in PRESETS:
        raise ValueError("unknown exam type")
    with _lock:
        cur = load()
        known = {c["id"] for c in CATALOG}
        cur[preset].update({k: bool(v) for k, v in allowed.items() if k in known})
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cur, indent=2))
    return cur


def allowed_event_types(allowed: dict[str, bool]) -> set[str]:
    """Event types that must never be raised under this set of choices."""
    return {e for c in CATALOG if allowed.get(c["id"], False) for e in c["events"]}
