"""Gesture debounce (fake clock) and arm-out detection."""

import numpy as np
import pytest

from companion.config import load_default
from companion.gestures.mapping import GestureDebouncer
from companion.gestures.recognizer import arm_out
from companion.perception.detector import Detection


@pytest.fixture
def deb():
    return GestureDebouncer(load_default().gestures)


def feed(deb, gesture, t0, t1, score=0.9, dt=1 / 30):
    """Show one gesture every frame from t0 to t1; return the commands that fired."""
    out, t = [], t0
    while t <= t1 + 1e-9:
        c = deb.update(gesture, score, t)
        if c:
            out.append((c.name, round(c.t, 2)))
        t += dt
    return out


def test_must_hold_before_firing(deb):
    assert feed(deb, "Thumb_Up", 0.0, 0.5) == []  # shorter than 0.6 s
    deb.update(None, 0.0, 0.55)
    fired = feed(deb, "Thumb_Up", 1.0, 1.7)
    assert [c for c, _ in fired] == ["stand"] and fired[0][1] >= 1.6 - 0.04


def test_stop_fires_faster(deb):
    fired = feed(deb, "Open_Palm", 0.0, 0.4)
    assert fired and fired[0][0] == "stop" and fired[0][1] <= 0.34


def test_fires_once_per_hold_and_repeat_is_blocked(deb):
    assert len(feed(deb, "Thumb_Up", 0.0, 3.0)) == 1  # held 3 s: still one command
    for t in (3.05, 3.2, 3.4, 3.5):  # hand really put down (longer than a dropout)
        deb.update(None, 0.0, t)
    assert [c for c, _ in feed(deb, "Thumb_Up", 3.6, 4.3)] == ["stand"]  # >2 s later: allowed
    deb2 = GestureDebouncer(load_default().gestures)
    feed(deb2, "Thumb_Up", 0.0, 0.7)
    deb2.update(None, 0.0, 0.75)
    assert feed(deb2, "Thumb_Up", 0.8, 1.6) == []  # within 2 s of the last "stand"


def with_pause():
    """A debouncer with the (normally switched-off) crossed-arms pause turned on."""
    from dataclasses import replace

    cfg = load_default().gestures
    return GestureDebouncer(replace(cfg, mapping={**cfg.mapping, "crossed_arms": "pause"}))


def test_new_gesture_meanings(deb):
    deb = with_pause()
    assert [c for c, _ in feed(deb, "Pointing_Up", 0.0, 0.8)] == ["follow_behind"]
    assert [c for c, _ in feed(deb, "Victory_left", 1.0, 1.8)] == ["follow_diagonal_left"]
    assert [c for c, _ in feed(deb, "crossed_arms", 2.0, 3.4)] == ["pause"]  # held longer
    assert [c for c, _ in feed(deb, "heart", 3.6, 4.4)] == ["heart"]
    assert feed(deb, "Victory", 4.6, 5.6) == []  # side unknown: ignored


def test_low_score_and_unknown_are_ignored(deb):
    assert feed(deb, "Thumb_Up", 0.0, 1.0, score=0.3) == []
    assert feed(deb, "Victory", 1.1, 2.5) == []  # not in the mapping (only Victory_left/right)


def test_flicker_restarts_hold(deb):
    out = []
    for i in range(30):  # alternates every frame: never held
        g = "Thumb_Up" if i % 2 else "Closed_Fist"
        c = deb.update(g, 0.9, i / 30)
        out += [c] if c else []
    assert out == []


def person_with_arm(side: str, out: bool) -> Detection:
    k = np.zeros((17, 3))
    k[5] = [260, 150, 0.9]  # left shoulder (image right if facing camera; doesn't matter)
    k[6] = [200, 150, 0.9]
    sh, el, wr = (5, 7, 9) if side == "left" else (6, 8, 10)
    other = (6, 8, 10) if side == "left" else (5, 7, 9)
    sx = k[sh, 0]
    direction = 1 if side == "left" else -1
    if out:
        k[el] = [sx + direction * 60, 155, 0.9]
        k[wr] = [sx + direction * 130, 152, 0.9]
    else:
        k[el] = [sx, 230, 0.9]
        k[wr] = [sx, 300, 0.9]
    k[other[1]] = [k[other[0], 0], 230, 0.9]
    k[other[2]] = [k[other[0], 0], 300, 0.9]
    return Detection((150, 50, 320, 450), 0.9, k)


def test_arm_out():
    assert arm_out(person_with_arm("left", True)) == "arm_out_left"
    assert arm_out(person_with_arm("right", True)) == "arm_out_right"
    assert arm_out(person_with_arm("left", False)) is None


def test_unitree_style_gestures_map(deb):
    assert [c for c, _ in feed(deb, "forward", 0.0, 0.8)] == ["follow_behind"]
    assert [c for c, _ in feed(deb, "greet", 3.0, 3.8)] == ["hello"]
    assert [c for c, _ in feed(deb, "photograph", 6.0, 6.8)] == ["photo"]


def test_thumb_down_maps_to_back_up_and_two_palms_is_off(deb):
    assert [c for c, _ in feed(deb, "Thumb_Down", 0.0, 0.8)] == ["back_up"]
    assert feed(deb, "two_palms", 3.0, 4.0) == []  # OFF since 2026-12-18 (false alarms)


def test_stop_is_never_repeat_blocked(deb):
    assert [c for c, _ in feed(deb, "Open_Palm", 0.0, 0.4)] == ["stop"]
    feed(deb, "forward", 0.5, 1.2)  # follow again
    assert [c for c, _ in feed(deb, "Open_Palm", 1.3, 1.7)] == ["stop"]  # 1.3 s later: works


def test_short_dropouts_dont_restart_the_hold(deb):
    out = []
    for i in range(12):  # 0.6 s at ~20 fps, every 4th frame the hand is missed
        t = i * 0.05
        c = deb.update(None if i % 4 == 3 else "Thumb_Up", 0.9, t)
        out += [c.name] if c else []
    c = deb.update("Thumb_Up", 0.9, 0.65)
    out += [c.name] if c else []
    assert out == ["stand"]


def test_pause_needs_a_longer_hold(deb):
    deb = with_pause()
    assert feed(deb, "crossed_arms", 0.0, 0.9) == []  # 0.9 s: not yet
    assert [c for c, _ in feed(deb, "crossed_arms", 0.95, 1.4)] == ["pause"]


def test_gestures_still_work_on_a_slow_computer(deb):
    # ~1 picture per second (WSL on the robot day): a held fist must still fire
    fired = [deb.update("Closed_Fist", 0.9, t) for t in (0.0, 1.0, 2.0, 3.0)]
    cmds = [c.name for c in fired if c]
    assert cmds == ["sit"]


def test_fast_camera_keeps_the_short_gap(deb):
    for i in range(30):  # 30 fps
        deb.update(None, 0.0, i / 30)
    assert abs(deb.gap_allowed() - 0.3) < 1e-9
    deb.update("Closed_Fist", 0.9, 1.0)
    assert deb.update("Closed_Fist", 0.9, 1.7) is None  # a 0.7 s gap restarts the hold


def test_i_love_you_sign_is_the_heart(deb):
    fired = [deb.update("ILoveYou", 0.8, i * 0.2) for i in range(6)]
    assert [c.name for c in fired if c] == ["heart"]
