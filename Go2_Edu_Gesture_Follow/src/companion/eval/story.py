"""Turn a run's event log into plain sentences: "you showed Forward -> I follow you".

Used by apps/make_story.py to caption a recording. One event per processed camera frame
(apps/run_pipeline.py --record): t, state, mode, gesture, person [x, y, heading],
sent [vx, vy, vyaw], blocked, commands (fired since the last frame), ignored [cmd, why].
"""

from __future__ import annotations

import math

GESTURE_WORDS = {
    "forward": "Forward hand", "Pointing_Up": "index finger up", "Open_Palm": "open palm",
    "Closed_Fist": "fist", "Thumb_Up": "thumb up", "Victory_left": "two fingers, left hand",
    "Victory_right": "two fingers, right hand", "arm_out_left": "left arm out",
    "arm_out_right": "right arm out", "heart": "heart", "dance": "dance",
    "greet": "palms together", "photograph": "photo frame", "two_palms": "two palms",
    "crossed_arms": "crossed arms",
}  # fmt: skip

COMMAND_WORDS = {
    "follow_behind": "I follow you, behind", "follow": "I follow you",
    "follow_diagonal_left": "I follow you, diagonally on your left",
    "follow_diagonal_right": "I follow you, diagonally on your right",
    "follow_side_left": "I walk beside you, on your left",
    "follow_side_right": "I walk beside you, on your right",
    "stop": "I stop", "sit": "I sit down", "stand": "I stand up", "heart": "I do the heart",
    "dance": "I dance", "hello": "I wave hello", "photo": "I take photos",
    "back_up": "I walk back", "pause": "pause / unpause", "lock_target": "I lock onto you",
    "unlock": "I forget the boss", "next_mode": "next follow mode",
}  # fmt: skip

STATE_WORDS = {
    ("LOCKING", "FOLLOW"): "locked onto you, following",
    ("FOLLOW", "LOST"): "I can't see you: looking around",
    ("LOST", "FOLLOW"): "found you again",
    ("LOST", "STOPPED"): "couldn't find you: waiting",
    ("BACKING", "STOPPED"): "backed up far enough",
}  # fmt: skip

BLOCKED_WORDS = {
    "too_close": "you're too close: standing still",
    "target_lost": "I can't see you",
    "killed": "kill switch on",
}  # fmt: skip


def gesture_text(name: str | None) -> str:
    if not name:
        return "-"
    return GESTURE_WORDS.get(name, name.replace("_", " "))


def command_text(name: str) -> str:
    key = name.removeprefix("key:")
    base = COMMAND_WORDS.get(key, key.replace("_", " ").replace("mode:", "mode "))
    return f"(key) {base}" if name.startswith("key:") else base


def motion_text(sent: list | None) -> str:
    """'walking forward 0.20 m/s, turning left' / 'standing still'."""
    if not sent:
        return "standing still"
    vx, vy, vyaw = sent
    parts = []
    speed = math.hypot(vx, vy)
    if speed > 0.02:
        if abs(vx) >= abs(vy):
            way = "forward" if vx > 0 else "backward"
        else:
            way = "to its left" if vy > 0 else "to its right"
        parts.append(f"walking {way} {speed:.2f} m/s")
    if abs(vyaw) > 0.05:
        parts.append("turning left" if vyaw > 0 else "turning right")
    return ", ".join(parts) if parts else "standing still"


def person_text(person: list | None) -> str:
    if not person:
        return "you: not seen"
    x, y = person[0], person[1]
    d, ang = math.hypot(x, y), math.degrees(math.atan2(y, x))
    side = "ahead" if abs(ang) < 5 else (f"{abs(ang):.0f} deg left" if ang > 0 else
                                         f"{abs(ang):.0f} deg right")  # fmt: skip
    return f"you: {d:.1f} m, {side}"


def story_lines(events: list[dict]) -> list[tuple[float, str]]:
    """(seconds since start, sentence) for everything worth telling, in order."""
    if not events:
        return []
    t0, lines = events[0]["t"], []
    prev_state, prev_blocked = None, None
    for e in events:
        t = e["t"] - t0
        cmds = e.get("commands") or []
        for c in cmds:
            g = gesture_text(e.get("gesture"))
            who = "key" if c.startswith("key:") else f"you showed {g}"
            lines.append((t, f"{who} -> {command_text(c)}"))
        if e.get("ignored"):
            what, why = e["ignored"]
            lines.append((t, f"refused '{command_text(what)}': {why}"))
        state = e.get("state")
        if prev_state is not None and state != prev_state:
            words = STATE_WORDS.get((prev_state, state))
            if words and not cmds:
                lines.append((t, words))
        blocked = e.get("blocked")
        if blocked != prev_blocked and blocked in BLOCKED_WORDS and state in ("FOLLOW", "LOST"):
            lines.append((t, BLOCKED_WORDS[blocked]))
        prev_state, prev_blocked = state, blocked
    return lines
