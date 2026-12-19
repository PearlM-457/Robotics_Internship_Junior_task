"""Commanded vs real walking speed, from a relay log (tools/jetson/command_relay.py).

    python apps/relay_report.py data/relay_2026-12-18_101500.csv

For every stretch where the laptop asked the robot to walk, it compares the commanded
speed with the robot's own measured speed (SportModeState) and how long it took to start.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def load(path: Path):
    cmds, states = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = float(r["t"])
            v = (float(r["vx"] or 0), float(r["vy"] or 0), float(r["vyaw"] or 0))
            if r["kind"] == "cmd":
                cmds.append((t, r["name"], v))
            elif r["kind"] == "state":
                states.append((t, v, float(r["body_height"] or 0)))
    return cmds, states


def report(cmds, states) -> dict:
    """Pair each state sample with the command in force at that moment."""
    pairs = []  # (commanded speed, measured speed)
    j = 0
    current = None
    for t, v, _ in states:
        while j < len(cmds) and cmds[j][0] <= t:
            current = cmds[j]
            j += 1
        if current is None or t - current[0] > 0.5:  # no fresh command: not walking
            continue
        c = math.hypot(*current[2][:2]) if current[1] == "Move" else 0.0
        pairs.append((c, math.hypot(*v[:2])))
    walking = [(c, m) for c, m in pairs if c > 0.02]
    out = {"samples": len(pairs), "walking_samples": len(walking)}
    if walking:
        out["commanded_mean"] = sum(c for c, _ in walking) / len(walking)
        out["measured_mean"] = sum(m for _, m in walking) / len(walking)
        out["ratio"] = out["measured_mean"] / max(out["commanded_mean"], 1e-6)
    starts = []  # time from the first Move after a pause to measured speed > 0.05
    k = 0
    for i, (t, name, v) in enumerate(cmds):
        if name != "Move" or math.hypot(*v[:2]) < 0.02:
            continue
        if i and cmds[i - 1][1] == "Move" and math.hypot(*cmds[i - 1][2][:2]) >= 0.02:
            continue
        while k < len(states) and states[k][0] < t:
            k += 1
        for ts, sv, _ in states[k:]:
            if ts - t > 3.0:
                break
            if math.hypot(*sv[:2]) > 0.05:
                starts.append(ts - t)
                break
    if starts:
        out["start_delay_s"] = sum(starts) / len(starts)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("log", type=Path)
    r = report(*load(ap.parse_args().log))
    if not r.get("walking_samples"):
        print("no walking in this log (or the relay was not armed: no robot speed recorded)")
        return
    print(f"while walking ({r['walking_samples']} samples):")
    print(f"  commanded speed  {r['commanded_mean']:.2f} m/s")
    print(f"  real speed       {r['measured_mean']:.2f} m/s  ({100 * r['ratio']:.0f}% of commanded)")
    if "start_delay_s" in r:
        print(f"  time to start walking after a command: {r['start_delay_s']:.2f} s")


if __name__ == "__main__":
    main()
