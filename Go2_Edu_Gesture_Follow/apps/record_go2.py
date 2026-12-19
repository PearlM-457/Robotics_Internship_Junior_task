"""GATE V1 (read-only): record the Go2's camera, SportModeState and LiDAR clouds.

Prepared, not run yet. Needs .venv-wsl or the lab Ubuntu machine, the robot booked,
and Marvarid's approval for V1 (docs/APPROVALS.md, docs/robot-day.md § V1).
Sends NO commands: only subscribes and asks for camera images.

    python apps/record_go2.py --interface eth0 --seconds 60

Writes data/recordings/<date_time>/: frames.mp4 (+ frames.jsonl times), state.npz,
cloud_*.npz (N x 3 points, robot frame). Then:
    python apps/demo_vision.py --source video:data/recordings/<...>/frames.mp4
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
from pathlib import Path

from companion.io.go2 import Go2CameraSource, Go2StateRecorder
from companion.io.recorder import RecordingSource


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--interface", required=True, help="network interface wired to the Go2")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--lidar-topic", default="rt/utlidar/cloud")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    folder = Path("data/recordings") / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    states = Go2StateRecorder(args.interface, args.lidar_topic)
    camera = RecordingSource(Go2CameraSource(args.interface), folder, fps=15.0)
    end = time.monotonic() + args.seconds
    n = 0
    try:
        while time.monotonic() < end:
            if camera.read() is not None:
                n += 1
            if n and n % 30 == 0:
                print(f"{n} frames, {len(states.states)} states, {len(states.clouds)} clouds")
    finally:
        camera.close()
        states.save(folder)
    print(f"saved to {folder}")


if __name__ == "__main__":
    main()
