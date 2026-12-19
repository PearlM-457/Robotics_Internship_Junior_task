"""Record hand shapes for our own gesture model (stage V0, webcam only).

    python apps/record_hand_shapes.py

Saves ONLY the 21 hand points per hand (numbers), never pictures, to
data/hand_shapes/<label>/<time>.npz. Then train: python apps/train_hand_shapes.py

How to record (about 10 minutes):
  1  "forward":  Unitree's Forward hand (bent hand), held still or moving a little.
  2  "none":     everything that is NOT forward: open palm (stop!), fist, thumb up,
                 pointing, two fingers, relaxed hands, scratching your head...
                 This class teaches the model what forward is NOT, so record a lot.
  Each take: press the number, then SPACE -> 3 s countdown -> 6 s recording.
  Do 4-6 takes per label: left AND right hand, near (1 m) and far (2-3 m),
  turned a bit left/right, different lighting. Aim for 300+ samples per label.
Keys: 1/2 choose label, SPACE record a take, Q quit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import cv2
import numpy as np

from companion.config import load_all
from companion.gestures.recognizer import GestureRecognizer
from companion.io.sources import open_source
from companion.perception.draw import INFO, TARGET, label

OUT = Path("data/hand_shapes")


def count(lbl: str) -> int:
    return sum(int(np.load(f)["hands"].shape[0]) for f in (OUT / lbl).glob("*.npz"))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="webcam")
    ap.add_argument("--labels", nargs="+", default=["forward", "none"])
    ap.add_argument("--seconds", type=float, default=6.0, help="length of one take [s]")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_all()
    d, cam = cfg.default, cfg.default.camera
    src = open_source(args.source, cam.width, cam.height, cam.webcam_index)
    rec = GestureRecognizer(Path(d.models.gesture))
    current, counts = args.labels[0], {lbl: count(lbl) for lbl in args.labels}
    phase, t_phase, take = "idle", 0.0, []

    while True:
        frame = src.read()
        if frame is None:
            break
        img, t = frame.image, frame.t
        res = rec(img, t, None)
        hands = res.hands or []
        now = time.monotonic()
        if phase == "countdown" and now >= t_phase:
            phase, t_phase, take = "recording", now + args.seconds, []
        elif phase == "recording":
            take += [np.asarray(h, np.float32)[:, :2] for h in hands]
            if now >= t_phase:
                phase = "idle"
                if take:
                    folder = OUT / current
                    folder.mkdir(parents=True, exist_ok=True)
                    name = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".npz"
                    np.savez(folder / name, hands=np.stack(take), label=current,
                             image_size=np.array(img.shape[1::-1]))  # fmt: skip
                    counts[current] += len(take)
                    print(f"saved {len(take)} {current!r} samples -> {folder / name}")

        for h in hands:
            for x, y in np.asarray(h)[:, :2]:
                cv2.circle(img, (int(x), int(y)), 3, (0, 200, 255), -1)
        label(img, f"label: {current}   " + "  ".join(f"{k}={v}" for k, v in counts.items()),
              (8, 8), INFO, 0.6)  # fmt: skip
        keys = "  ".join(f"{i + 1}={lbl}" for i, lbl in enumerate(args.labels))
        label(img, f"{keys}   SPACE record   Q quit", (8, 40), INFO, 0.5)
        if phase == "countdown":
            label(img, f"get ready: {int(t_phase - now) + 1}", (8, 90), TARGET, 1.2)
        elif phase == "recording":
            label(img, f"RECORDING {current}  {t_phase - now:.0f} s  ({len(take)})",
                  (8, 90), (0, 0, 190), 1.0)  # fmt: skip
        cv2.imshow("Record hand shapes (only hand points are saved)", img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if phase == "idle" and ord("1") <= key < ord("1") + len(args.labels):
            current = args.labels[key - ord("1")]
        if phase == "idle" and key == ord(" "):
            phase, t_phase = "countdown", now + 3.0
    rec.close()
    src.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
