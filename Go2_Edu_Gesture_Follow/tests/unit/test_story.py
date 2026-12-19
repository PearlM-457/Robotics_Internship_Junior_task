"""Story captions: decisions become sentences, and a recording becomes a captioned video."""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from companion.eval.story import motion_text, person_text, story_lines


def ev(t, state="FOLLOW", gesture=None, commands=(), sent=(0.2, 0.0, 0.0), **kw):
    return {"t": t, "state": state, "mode": "behind", "gesture": gesture,
            "person": [2.0, 0.3, 3.1], "sent": list(sent), "blocked": None,
            "commands": list(commands), "ignored": None, **kw}  # fmt: skip


def test_sentences_for_gestures_refusals_and_states():
    events = [
        ev(100.0, "IDLE", sent=(0, 0, 0)),
        ev(100.5, "LOCKING", "forward", ["follow_behind"]),
        ev(101.0, "FOLLOW"),
        ev(102.0, "STOPPED", "Open_Palm", ["stop"], sent=(0, 0, 0)),
        ev(103.0, "STOPPED", "two_palms", ["back_up"], ignored=["back_up", "no LiDAR"]),
        ev(104.0, "FOLLOW", "forward", ["follow_behind"]),
        ev(105.0, "LOST", blocked="target_lost", sent=(0, 0, 0.3)),
    ]
    text = [s for _, s in story_lines(events)]
    assert "you showed Forward hand -> I follow you, behind" in text
    assert "you showed open palm -> I stop" in text
    assert "refused 'I walk back': no LiDAR" in text
    assert "I can't see you: looking around" in text
    assert story_lines(events)[0][0] == 0.5  # seconds since the start


def test_motion_and_person_words():
    assert motion_text([0.2, 0.0, 0.3]) == "walking forward 0.20 m/s, turning left"
    assert motion_text([0.0, -0.2, 0.0]) == "walking to its right 0.20 m/s"
    assert motion_text(None) == "standing still"
    assert person_text([2.0, 0.0, 0.0]) == "you: 2.0 m, ahead"
    assert person_text(None) == "you: not seen"


def test_make_story_writes_video_and_text(tmp_path, monkeypatch):
    times = [500.0 + i / 15 for i in range(20)]
    w = cv2.VideoWriter(str(tmp_path / "frames.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15.0,
                        (320, 240))  # fmt: skip
    for _ in times:
        w.write(np.full((240, 320, 3), 90, np.uint8))
    w.release()
    (tmp_path / "frames.jsonl").write_text(
        "".join(json.dumps({"i": i, "t": t}) + "\n" for i, t in enumerate(times))
    )
    events = [ev(t) for t in times]
    events[5]["commands"], events[5]["gesture"] = ["stop"], "Open_Palm"
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    app = Path(__file__).resolve().parents[2] / "apps" / "make_story.py"
    spec = importlib.util.spec_from_file_location("make_story", app)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["make_story", str(tmp_path)])
    mod.main()
    assert "you showed open palm -> I stop" in (tmp_path / "story.txt").read_text()
    cap = cv2.VideoCapture(str(tmp_path / "story.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
