"""What counts as suspicious in an exam, and how much each thing weighs.

The system observes; a mentor decides. Every event below has a weight (how much it adds to a
student's suspicion score) and a severity. Things that are normal exam behaviour are listed in
NOT_FLAGGED and are never raised, however long they last.

All times are seconds. They are defaults for a seated written exam with a camera at the front
of the room; an administrator can change them per exam.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ProctorPolicy:
    # --- gaze (head direction, measured against the person's OWN usual direction) ---
    gaze_enabled: bool = True
    # standing compared with the row, for a student who never sat still long enough to learn a seat. Off: from
    # room 403's corner camera seated students near it look as tall as a standing one (16 Dec, exam 49 replay:
    # as many false alarms as real ones). Needs a trained standing model.
    standing_without_seat: bool = False
    side_yaw_deg: float = 32.0  # head turned this far from the person's usual direction = "looking aside"
    back_yaw_deg: float = 62.0  # ... this far = "looking behind"
    gaze_dwell_s: float = 4.0  # continuous look aside before an event (shorter = a normal glance)
    gaze_down_side_dwell_s: float = 3.0  # looking aside AND down (towards a neighbour's paper/lap)
    back_dwell_s: float = 3.0
    glance_min_s: float = 1.0  # a glance shorter than this is ignored
    glance_count: int = 5  # repeated glances to the same side ...
    glance_window_s: float = 90.0  # ... inside this window = one event
    gaze_gap_tolerance_s: float = 1.2  # a missing/uncertain sample does not break a look

    # --- devices and presence ---
    phone_enabled: bool = True
    phone_dwell_s: float = 2.0  # phone seen near a person for this long (see ExamRules.phone_*)
    photo_min_samples: int = 2  # phone pointed at a screen or paper in 2 of the last 4 samples (~1 s): a photo is quick
    photo_window: int = 4
    left_seat_s: float = 120.0  # a known student missing from their seat this long (info only)
    object_dwell_s: float = 5.0  # laptop / book in front of a person this long
    unknown_after_s: float = 60.0  # a clearly seen face that matches nobody, for this long

    # --- exam type and what is allowed (see app/proctor/criteria.py) ---
    exam_type: str = "paper"
    allowed: dict = field(default_factory=dict)

    # --- scoring ---
    score_decay_s: float = 900.0  # an event loses weight over ~15 minutes
    watch_at: float = 25.0
    review_at: float = 55.0

    def as_dict(self) -> dict:
        return asdict(self)


# type -> (category, severity, weight, plain label)
EVENT_TYPES: dict[str, tuple[str, str, float, str]] = {
    "phone_photo": ("device", "critical", 70.0, "Photographing the screen or paper"),
    "phone_held": ("device", "high", 50.0, "Phone with the student"),
    "photo_pose": ("device", "critical", 60.0, "Hands up as if taking a photo"),
    "hands_hidden": ("device", "high", 30.0, "Hands under the desk, looking down"),
    "head_down_still": ("device", "high", 40.0, "Head far down and still"),
    "talking": ("gaze", "watch", 18.0, "Talking to a neighbour"),  # watch until a trained talking model exists
    "stood_up": ("presence", "high", 30.0, "Stood up during the exam"),
    "head_hands": ("device", "watch", 20.0, "Head down, hands at the head or face covered"),
    "one_hand_hidden": ("device", "watch", 16.0, "One hand hidden below the desk"),
    "unnatural_pose": ("gaze", "watch", 18.0, "Leaning or turned out of the sitting position"),
    "phone_visible": ("device", "high", 45.0, "Phone visible"),
    "gaze_aside_down": ("gaze", "watch", 22.0, "Looking towards a neighbour's desk"),
    "gaze_aside": ("gaze", "watch", 14.0, "Looking aside for a long time"),
    "gaze_repeated": ("gaze", "watch", 18.0, "Repeated glances to the same side"),
    "looking_behind": ("gaze", "watch", 18.0, "Looking behind"),
    "extra_person": ("presence", "watch", 0.0, "More people than expected"),
    "restricted_zone": ("zone", "watch", 0.0, "Person in restricted area"),
    "left_seat": ("presence", "info", 4.0, "Away from the seat"),
    "laptop_visible": ("device", "watch", 14.0, "Laptop in front of the student"),
    "book_visible": ("device", "watch", 12.0, "Book or notes on the desk"),
    "calculator_visible": ("device", "watch", 10.0, "Calculator on the desk"),
    "unknown_person": ("presence", "watch", 10.0, "Face not on the student list"),
    "repeated_head_turns": ("gaze", "info", 6.0, "Repeated head turns"),
    "close_interaction": ("gaze", "watch", 10.0, "Neighbours close, facing each other"),
}

CRITERIA = [
    {"flag": "Phone in view of the camera (hand, desk, lap) for 2 s or more", "severity": "high",
     "why": "Phones are the clearest exam-room signal. A mentor still confirms (it may be a calculator or a permitted device)."},
    {"flag": "Head turned aside 4 s or more, towards a neighbour", "severity": "watch",
     "why": "A long stare at a neighbour's desk. A short glance (under 4 s) is normal and is not raised."},
    {"flag": "Head turned aside and down 3 s or more, towards a neighbour", "severity": "watch",
     "why": "Looking at a neighbour's paper or lap is the typical copying pose."},
    {"flag": "5 or more glances to the same side within 90 s", "severity": "watch",
     "why": "Many short looks add up even when each one is short."},
    {"flag": "Looking behind for 3 s or more", "severity": "watch",
     "why": "Talking to or reading from someone behind. Rare for an honest student."},
    {"flag": "Extra person in view / person in a restricted zone", "severity": "watch",
     "why": "Rooms have a known head count and zones (e.g. the mentor's desk) set per exam."},
    {"flag": "Known student away from the seat for 2 min or more", "severity": "info",
     "why": "Leaving is often allowed (toilet). It is logged so the mentor can compare with the mentor's own notes."},
]

NOT_FLAGGED = [
    "Head down, reading or writing on own paper or laptop (the normal exam pose)",
    "Looking up at the ceiling or into the distance to think (under 10 s of 'up' is ignored altogether)",
    "Looking at the front of the room, board or mentor",
    "A glance aside shorter than 4 s (one glance is not copying)",
    "Stretching, scratching, drinking water, adjusting a hijab or glasses",
    "Face not visible because of a low head or hair: this is 'not measured', never 'suspicious'",
]
