"""Compare the commands of two recordings: real robot vs sim, or before vs after a change.

    python apps/compare_commands.py experiments/robot_v1 experiments/robot_v1_sim

Each folder needs an events.jsonl, written by run_pipeline.py --record (or by
replay.py on the same recording). Events are matched by camera-frame time, so a
recording and its replay line up frame by frame. Prints how often the robot state and
the gesture agree and how far apart the speed commands are, and writes
comparison.csv (one row per matched frame) into the first folder.

Typical use:
  1. Robot day: python apps/run_pipeline.py --source go2 --robot mock --interface eth0
                --record experiments/robot_v1          (robot does not move)
  2. At home:   python apps/replay.py experiments/robot_v1 --robot mock
                --record experiments/robot_v1_replay --headless
  3.            python apps/compare_commands.py experiments/robot_v1 experiments/robot_v1_replay
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(folder: Path) -> list[dict]:
    path = folder / "events.jsonl"
    if not path.is_file():
        raise SystemExit(f"{path} not found: record with run_pipeline.py --record {folder}")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def match(a: list[dict], b: list[dict], tol: float = 0.02) -> list[tuple[dict, dict]]:
    """Pairs of events whose frame times agree within tol [s].

    A replay of a recording carries the original capture times, so the two runs share one
    clock: matched directly. Runs on different clocks (e.g. two separate sim runs) are
    matched by time since their first event.
    """
    if not a or not b:
        return []
    ta = np.array([e["t"] for e in a])
    tb = np.array([e["t"] for e in b])
    same_clock = abs(ta[0] - tb[0]) < 5.0
    if not same_clock:
        ta, tb = ta - ta[0], tb - tb[0]
    pairs = []
    for i, t in enumerate(ta):
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) <= tol:
            pairs.append((a[i], b[j]))
    return pairs


def vel(e: dict) -> np.ndarray:
    return np.array(e["sent"] if e.get("sent") is not None else [0.0, 0.0, 0.0], dtype=float)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("first", type=Path, help="e.g. the real-robot recording")
    ap.add_argument("second", type=Path, help="e.g. its replay in the sim")
    ap.add_argument("--tol", type=float, default=0.02, help="frame-time match tolerance [s]")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    a, b = load(args.first), load(args.second)
    pairs = match(a, b, args.tol)
    print(f"{args.first.name}: {len(a)} events   {args.second.name}: {len(b)} events   "
          f"matched: {len(pairs)}")  # fmt: skip
    if not pairs:
        raise SystemExit("no frames matched: were both made from the same recording?")
    d = np.array([vel(x) - vel(y) for x, y in pairs])
    same_state = np.mean([x.get("state") == y.get("state") for x, y in pairs])
    same_gesture = np.mean([x.get("gesture") == y.get("gesture") for x, y in pairs])
    print(f"same robot state:  {same_state * 100:.1f} %")
    print(f"same gesture seen: {same_gesture * 100:.1f} %")
    for k, name, unit in ((0, "vx (forward)", "m/s"), (1, "vy (sideways)", "m/s"),
                          (2, "vyaw (turn)", "rad/s")):  # fmt: skip
        print(f"{name:>14}: mean difference {np.mean(np.abs(d[:, k])):.3f} {unit}, "
              f"largest {np.max(np.abs(d[:, k])):.3f} {unit}")  # fmt: skip
    out = args.first / "comparison.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "state_1", "state_2", "gesture_1", "gesture_2",
                    "vx_1", "vx_2", "vy_1", "vy_2", "vyaw_1", "vyaw_2"])  # fmt: skip
        t0 = pairs[0][0]["t"]
        for x, y in pairs:
            both = np.stack([vel(x), vel(y)], axis=1).ravel()  # vx_1 vx_2 vy_1 vy_2 ...
            w.writerow([round(x["t"] - t0, 3), x.get("state"), y.get("state"),
                        x.get("gesture"), y.get("gesture"),
                        *[round(float(v), 3) for v in both]])  # fmt: skip
    print(f"frame by frame -> {out}")


if __name__ == "__main__":
    main()
