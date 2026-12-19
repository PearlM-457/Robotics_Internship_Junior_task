"""Measure gesture recognition on labelled clips.

Folder layout (record with your phone or webcam, ~5 s each, gesture held ~2 s in the middle):
    data/clips/gestures/stop/*.mp4        open palm
    data/clips/gestures/follow/*.mp4      thumb up
    data/clips/gestures/sit/*.mp4         fist
    data/clips/gestures/stand/*.mp4       victory
    data/clips/gestures/lock_target/*.mp4 index finger up
    data/clips/gestures/side_left/*.mp4   left arm straight out
    data/clips/gestures/none/*.mp4        talking, waving, walking: NO command should fire
Aim for 5 clips per label, 2-3 m from the camera, different people/clothes if possible.

    python apps/eval_gestures.py

Prints per label: accuracy (right command fired), wrong commands, latency (clip start ->
command), and false triggers per minute on the "none" clips.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from companion.config import load_all
from companion.gestures.mapping import GestureDebouncer
from companion.gestures.recognizer import GestureRecognizer, arm_out
from companion.io.sources import VideoSource
from companion.perception.detector import PoseDetector
from companion.perception.tracker import Tracker


def run_clip(path: Path, cfg, detector, recognizer) -> tuple[list[tuple[str, float]], float]:
    d = cfg.default
    tracker = Tracker(d.perception.track_iou_min, d.perception.track_max_lost)
    deb = GestureDebouncer(d.gestures)
    src = VideoSource(path)
    fired, t = [], 0.0
    while (frame := src.read()) is not None:
        t = frame.t
        tracker.update(detector(frame.image), t)
        if not tracker.target_exists:
            tracker.lock_nearest_center(frame.image.shape[1])
        tgt = tracker.target
        res = recognizer(frame.image, t, tgt.det.box if tgt is not None else None)
        name, score = res.name, res.score
        if name is None and tgt is not None and arm_out(tgt.det):
            name, score = arm_out(tgt.det), 1.0
        cmd = deb.update(name, score, t)
        if cmd:
            fired.append((cmd.name, t))
    src.close()
    return fired, t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--clips", type=Path, default=Path("data/clips/gestures"))
    args = ap.parse_args()
    cfg = load_all()
    d = cfg.default
    detector = PoseDetector(Path(d.models.person_pose), d.perception.conf, d.perception.iou)
    stats = defaultdict(lambda: {"clips": 0, "correct": 0, "wrong": 0, "latency": []})
    none_seconds, none_triggers = 0.0, 0
    for label_dir in sorted(p for p in args.clips.iterdir() if p.is_dir()):
        for clip in sorted(label_dir.glob("*.mp4")):
            recognizer = GestureRecognizer(Path(d.models.gesture))  # fresh timestamps per clip
            fired, length = run_clip(clip, cfg, detector, recognizer)
            recognizer.close()
            s = stats[label_dir.name]
            s["clips"] += 1
            if label_dir.name == "none":
                none_seconds += length
                none_triggers += len(fired)
                continue
            right = [t for name, t in fired if name == label_dir.name]
            s["wrong"] += sum(1 for name, _ in fired if name != label_dir.name)
            if right:
                s["correct"] += 1
                s["latency"].append(right[0])
            print(f"{clip}: fired {fired}")
    print("\n| Label | Clips | Accuracy | Wrong commands | First fire (median, s) |")
    print("|---|---|---|---|---|")
    for label, s in sorted(stats.items()):
        if label == "none":
            continue
        lat = sorted(s["latency"])
        med = f"{lat[len(lat) // 2]:.2f}" if lat else "-"
        acc = 100 * s["correct"] / s["clips"]
        print(f"| {label} | {s['clips']} | {acc:.0f} % | {s['wrong']} | {med} |")
    if none_seconds:
        print(
            f"\nFalse triggers on 'none' clips: {none_triggers} in {none_seconds:.0f} s "
            f"= {60 * none_triggers / none_seconds:.1f} per minute"
        )


if __name__ == "__main__":
    main()
