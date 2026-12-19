"""Live person detection, tracking, distance and bearing on the webcam or a video.

    python apps/demo_vision.py --source webcam
    python apps/demo_vision.py --source video:data/clips/walk.mp4

Keys: L = lock the person nearest the centre, U = unlock, Q / ESC = quit.
The locked target is green; others are grey. Shown: track ID, distance, bearing, facing.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2

from companion.config import CONFIG_DIR, load_all
from companion.io.sources import open_source
from companion.perception.detector import PoseDetector
from companion.perception.distance import PersonEstimator, load_k
from companion.perception.draw import INFO, OTHER, TARGET, label
from companion.perception.tracker import Tracker

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
            (13, 15), (12, 14), (14, 16)]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="webcam", help="webcam | video:<path>")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_all(args.config)
    cam, per = cfg.default.camera, cfg.default.perception

    src = open_source(args.source, cam.width, cam.height, cam.webcam_index)
    detector = PoseDetector(Path(cfg.default.models.person_pose), per.conf, per.iou)
    tracker = Tracker(per.track_iou_min, per.track_max_lost)
    estimator = None
    fps, last = 0.0, time.perf_counter()

    while True:
        frame = src.read()
        if frame is None:
            break
        img = frame.image
        if estimator is None:
            calib = load_k("webcam", (args.config or CONFIG_DIR) / "calibration.yaml")
            estimator = PersonEstimator(
                img.shape[1], cam.hfov_webcam_deg, per.person_height_m, per.camera_x_webcam_m, calib
            )
        tracks = tracker.update(detector(img), frame.t)
        for tr in tracks:
            p = estimator.person(tr.det, tr.track_id, frame.t)
            is_target = tr.track_id == tracker.target_id
            color = TARGET if is_target else OTHER
            x1, y1, x2, y2 = map(int, tr.det.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if is_target else 2)
            k = tr.det.keypoints
            for a, b in SKELETON:
                if k[a, 2] > 0.5 and k[b, 2] > 0.5:
                    cv2.line(img, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), color, 2)
            text = (
                f"#{tr.track_id} {math.hypot(p.x, p.y):.1f} m  "
                f"{math.degrees(math.atan2(p.y, p.x)):+.0f} deg  "
                f"faces {math.degrees(p.heading):+.0f}"
            )
            label(img, text, (x1, y1 - 24), color)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        status = f"FPS {fps:4.1f}  target: {tracker.target_id or '-'}   L lock  U unlock  Q quit"
        label(img, status, (8, 8), INFO, scale=0.6)
        cv2.imshow("Go2 Companion - vision", img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("l"):
            tracker.lock_nearest_center(img.shape[1])
        if key == ord("u"):
            tracker.unlock()
    src.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
