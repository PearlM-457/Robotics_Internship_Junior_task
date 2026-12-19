"""Caption a recorded run: what the robot saw, what it decided, and why (stage V0, offline).

    python apps/make_story.py experiments/robot_v1

Needs a folder made with run_pipeline.py --record (frames.mp4 + frames.jsonl +
events.jsonl), from the real robot or the sim. Writes, into the same folder:
  story.mp4   the camera video with captions: state, gesture seen, your distance, its
              motion, and the latest decision ("you showed Forward -> I follow you")
  story.txt   the same decisions as timed sentences, to scan quickly
Everything stays on this computer.
"""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import cv2

from companion.eval.story import gesture_text, motion_text, person_text, story_lines
from companion.io.sources import VideoSource
from companion.perception.draw import INFO, TARGET, label

SHOW_S = 3.0  # how long a decision stays on screen [s]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("folder", type=Path, help="a recording made with --record")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    folder = args.folder
    events_path, video = folder / "events.jsonl", folder / "frames.mp4"
    for p in (events_path, video):
        if not p.is_file():
            raise SystemExit(f"{p} not found: record with run_pipeline.py --record {folder}")
    with events_path.open(encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    if not events:
        raise SystemExit("events.jsonl is empty")
    lines = story_lines(events)
    t0 = events[0]["t"]
    (folder / "story.txt").write_text(
        "".join(f"{t:7.1f} s  {s}\n" for t, s in lines) or "(nothing happened)\n",
        encoding="utf-8",
    )
    times = [e["t"] for e in events]
    src = VideoSource(video)
    writer, n = None, 0
    while (frame := src.read()) is not None:
        img = frame.image
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(folder / "story.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     src.fps, (w, h))  # fmt: skip
        i = bisect.bisect_right(times, frame.t) - 1  # latest decision at this frame
        e = events[max(i, 0)]
        t = frame.t - t0
        label(img, f"{t:6.1f} s   {e.get('state')}  mode {e.get('mode')}", (8, 8), INFO, 0.6)
        label(img, f"sees: {gesture_text(e.get('gesture'))}", (8, 36), INFO, 0.6)
        label(img, person_text(e.get("person")), (8, 64), INFO, 0.6)
        label(img, motion_text(e.get("sent")), (8, 92), INFO, 0.6)
        recent = [s for ts, s in lines if 0 <= t - ts <= SHOW_S]
        if recent:
            label(img, recent[-1], (8, img.shape[0] - 40), TARGET, 0.7)
        writer.write(img)
        n += 1
    if writer is not None:
        writer.release()
    print(
        f"{len(lines)} decisions, {n} frames -> {folder / 'story.mp4'} and {folder / 'story.txt'}"
    )


if __name__ == "__main__":
    main()
