"""Calibrate camera distance: stand at 3 marked distances from the camera.

For each distance: press SPACE at the laptop, walk to the mark (6 s countdown), stand
still facing the camera; it then measures you for 1 s by itself. No need to walk back.

    python apps/calibrate_distance.py --source webcam                      # 2, 3, 4 m
    python apps/calibrate_distance.py --source webcam --distances 2 2.5 3  # small room

Saves K (distance = K / box height in pixels) to configs/calibration.yaml under the
source name, and prints the error at each distance. Use a tape measure from the camera
lens to your feet; stand straight, whole body in view.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from companion.config import CONFIG_DIR, load_all
from companion.io.sources import open_source
from companion.perception.distance import is_clipped
from companion.perception.detector import PoseDetector
from companion.perception.distance import fit_k
from companion.perception.draw import INFO, TARGET, label

DISTANCES = [2.0, 3.0, 4.0]  # a laptop webcam can't see a whole standing person at 1 m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="webcam")
    ap.add_argument("--name", default="webcam", help="calibration entry name (webcam / go2)")
    ap.add_argument("--interface", default=None, help="--source go2: the robot's network cable")
    ap.add_argument(
        "--distances",
        type=float,
        nargs="+",
        default=DISTANCES,
        help="where you will stand [m], e.g. 2 2.5 3",
    )
    args = ap.parse_args()
    cfg = load_all()
    cam = cfg.default.camera
    src = open_source(args.source, cam.width, cam.height, cam.webcam_index, args.interface)
    det = PoseDetector(Path(cfg.default.models.person_pose), cfg.default.perception.conf)
    samples: list[tuple[float, float]] = []
    distances = args.distances
    countdown_end: float | None = None
    heights: list[float] = []
    import time

    while len(samples) < len(distances):
        frame = src.read()
        if frame is None:
            break
        img = frame.image
        want = distances[len(samples)]
        dets = det(img)
        best = max(dets, key=lambda x: x.height) if dets else None
        if best is not None:
            x1, y1, x2, y2 = map(int, best.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), TARGET, 3)
        now = time.monotonic()
        if countdown_end is None:
            msg = f"{len(samples)}/{len(distances)} done. Press SPACE, then stand at {want:g} m"
        elif now < countdown_end:
            msg = f"Go to {want:g} m and stand still ... {countdown_end - now:.0f}"
        else:
            msg = f"Measuring at {want:g} m - stand still"
            if best is not None and not is_clipped(best, img.shape[0]):
                heights.append(best.height)
            elif best is not None:
                msg = f"Measuring at {want:g} m - you are CUT OFF (head or feet): step back"
            if now > countdown_end + 1.0:
                if len(heights) >= 5:
                    samples.append((want, float(np.median(heights))))
                    print(f"{want:g} m: box height {samples[-1][1]:.0f} px")
                else:
                    print(f"{want:g} m: you were not fully visible (head or feet cut off) - "
                          "try again, further away or with the camera tilted up a little")
                countdown_end, heights = None, []
        label(img, msg, (8, 8), INFO, scale=0.7)
        if countdown_end is not None and now < countdown_end:
            cv2.putText(
                img,
                f"{countdown_end - now:.0f}",
                (img.shape[1] // 2 - 30, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                4,
                TARGET,
                8,
            )
        cv2.imshow("calibrate distance (ESC to stop)", img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord(" ") and countdown_end is None:
            countdown_end = time.monotonic() + 6.0
    src.close()
    cv2.destroyAllWindows()
    if len(samples) < 2:
        raise SystemExit("not enough samples")

    k = fit_k(samples)
    for d, h in samples:
        print(f"  at {d:g} m -> estimated {k / h:.2f} m (error {k / h - d:+.2f} m)")
    path = CONFIG_DIR / "calibration.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data = data or {}
    data[args.name] = {"k": round(k, 1), "samples": [[d, round(h, 1)] for d, h in samples]}
    path.write_text(
        "# distance = k / box height [px]; written by apps/calibrate_distance.py\n"
        + yaml.safe_dump(data),
        encoding="utf-8",
    )
    print(f"saved K = {k:.0f} to {path}")


if __name__ == "__main__":
    main()
