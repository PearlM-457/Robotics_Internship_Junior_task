"""Re-ID on a real clip of two people crossing (skipped until the clip exists).

Record data/clips/crossing.mp4 with your phone (landscape, 3-4 m away): you walk slowly
left to right, a friend in DIFFERENT coloured clothes walks right to left in front of
you, so you are hidden for a moment. 10-15 s is enough.

Counts how often the locked target ID changes. With re-ID the robot should end up
locked on you again (one planned switch, back to you), and never on the friend.
"""

from pathlib import Path

import pytest

CLIP = Path(__file__).resolve().parents[2] / "data" / "clips" / "crossing.mp4"
MODEL = Path(__file__).resolve().parents[2] / "data" / "models" / "yolo11n-pose.onnx"
pytestmark = pytest.mark.skipif(not (CLIP.is_file() and MODEL.is_file()),
                                reason="record data/clips/crossing.mp4 first")  # fmt: skip


def run(use_reid: bool):
    from companion.config import load_all
    from companion.io.sources import VideoSource
    from companion.perception.detector import PoseDetector
    from companion.pipeline import Perception

    cfg = load_all()
    p = Perception(cfg, PoseDetector(MODEL), None, "webcam")
    p.use_reid = use_reid
    src = VideoSource(CLIP)
    ids, first = [], True
    while (frame := src.read()) is not None:
        if first:
            p.request_lock()  # lock whoever is nearest the centre at the start
            first = False
        p.process(frame)
        if p.tracker.target_id is not None and (not ids or ids[-1] != p.tracker.target_id):
            ids.append(p.tracker.target_id)
    return ids, p.reid_events


def test_reid_keeps_the_same_person():
    without, _ = run(False)
    with_reid, events = run(True)
    print(f"target ids without re-ID: {without}; with re-ID: {with_reid}; re-ID events {events}")
    assert with_reid, "never locked anyone"
    assert len(with_reid) <= len(without) + 1
