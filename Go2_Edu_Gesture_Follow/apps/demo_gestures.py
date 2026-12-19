"""Live gestures on the webcam: raw gesture, hold progress, and the Command that fires.

    python apps/demo_gestures.py
    python apps/demo_gestures.py --source video:data/clips/gestures/stop/1.mp4

The person nearest the image centre is locked automatically (press L to re-lock); only
their gestures are used. Cheat sheet: docs/gestures.md
  open palm = stop          fist = sit              thumb up = stand
  Unitree "Forward" (bent hand, needs the trained model) or index up = follow behind
  two fingers = diagonal on that hand's side       arm straight out = walk on that side
  heart (both hands) = heart    palms together = hello wave    finger frame = photo
  sway side to side = dance     cross arms = pause / unpause
The top line shows the robot's state (e.g. PAUSED) as the real pipeline would see it, and
what our hand-shape model thinks of your hand ("model: forward 0.93").
Photos are saved only on this computer (photos.folder in configs/default.yaml).
Keys: L re-lock, P photo, Q quit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from companion.behaviour.state_machine import Behaviour
from companion.config import load_all
from companion.gestures.hand_shapes import (
    HandShapeClassifier,
    finger_curled,
    finger_extended,
    l_shape,
)
from companion.gestures.mapping import GestureDebouncer
from companion.gestures.recognizer import GestureRecognizer, arm_out_check
from companion.gestures.rules import DanceDetector, read_gesture, two_palms_body
from companion.io.photos import PhotoTaker
from companion.io.sources import open_source
from companion.perception.detector import PoseDetector
from companion.perception.draw import INFO, TARGET, label
from companion.perception.tracker import Tracker


def hand_hint(h) -> str:
    """Short text under each hand: is it an "L" for the photo frame, and if not, why."""
    if l_shape(h):
        return "L ok"
    if not finger_extended(h, "index"):
        return "L? index not straight"
    if not all(finger_curled(h, f) for f in ("middle", "ring", "pinky")):
        return "L? fold the other 3 fingers"
    return "L? thumb more sideways"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="webcam")
    args = ap.parse_args()
    cfg = load_all()
    d, cam = cfg.default, cfg.default.camera
    src = open_source(args.source, cam.width, cam.height, cam.webcam_index)
    detector = PoseDetector(Path(d.models.person_pose), d.perception.conf, d.perception.iou)
    tracker = Tracker(d.perception.track_iou_min, d.perception.track_max_lost)
    recognizer = GestureRecognizer(Path(d.models.gesture))
    debouncer = GestureDebouncer(d.gestures)
    fired: list[str] = []
    dance = DanceDetector()
    behaviour = Behaviour()  # pretend robot state, so you see PAUSED / FOLLOW / SITTING
    shapes = HandShapeClassifier.load(Path(d.models.hand_shapes))
    photos = PhotoTaker(d.photos)

    while True:
        frame = src.read()
        if frame is None:
            break
        img, t = frame.image, frame.t
        tracker.update(detector(img), t)
        if tracker.target_id is None or not tracker.target_exists:
            tracker.lock_nearest_center(img.shape[1])
        target = tracker.target
        det = target.det if target is not None else None
        g = d.gestures
        name, score, res = read_gesture(recognizer, img, t, det, dance, g.only_target,
                                        shapes, g.shape_min_prob)  # fmt: skip
        cmd = debouncer.update(name, score, t)
        if cmd:
            out = behaviour.command(cmd)
            extra = f"  -> {out.action.upper()}" if out.action else ""
            fired = (fired + [f"{cmd.name} @ {t:.1f}s{extra}"])[-5:]
            if out.action == "photo":
                photos.start(t)
        behaviour.perception(t, target is not None, target is not None)
        photo_msg = photos.update(t, img)  # saves the clean frame, before anything is drawn

        if target is not None:
            x1, y1, x2, y2 = map(int, target.det.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), TARGET, 3)
        for h in res.hands or []:
            for x, y in [p[:2] for p in h]:
                cv2.circle(img, (int(x), int(y)), 3, (0, 200, 255), -1)
            # what the photo-frame rule sees for this hand: "L" or why not
            wx, wy = map(int, h[0][:2])
            label(img, hand_hint(h), (max(0, wx - 40), min(img.shape[0] - 30, wy + 10)), INFO, 0.5)
        n_hands = len(res.hands or [])
        label(img, f"hands seen: {n_hands}", (img.shape[1] - 230, 40), INFO, 0.6)
        if det is not None:  # why the body gestures don't fire ("OK" = they would)
            why_palms = two_palms_body(det)
            _, why_arm = arm_out_check(det)
            y0 = img.shape[0] - 130
            label(img, "two palms: " + (why_palms or "OK"), (8, y0), INFO, 0.5)
            label(img, why_arm or "arm out: OK", (8, y0 + 22), INFO, 0.5)
        if shapes is not None and res.hands:
            lbl, prob = shapes.predict(res.hands[0])
            label(img, f"model: {lbl} {prob:.2f}", (img.shape[1] - 230, 8), INFO, 0.6)
        if photo_msg:
            label(img, photo_msg, (8, img.shape[0] // 2), (0, 0, 190), scale=1.0)
        label(
            img,
            f"seen: {name or '-'} ({score:.2f})   robot: {behaviour.state.value} {behaviour.mode}",
            (8, 8),
            INFO,
            scale=0.7,
        )
        ign = behaviour.last_ignored
        if ign and t - ign[2] < 4.0:
            label(img, f"ignored {ign[0]}: {ign[1]}", (8, img.shape[0] - 90), (0, 0, 190), 0.6)
        if behaviour.state.value == "PAUSED":
            label(
                img,
                "PAUSED - cross arms again to resume",
                (8, img.shape[0] - 50),
                (0, 0, 190),
                scale=0.9,
            )
        bar = int(200 * debouncer.progress(t))
        cv2.rectangle(img, (8, 44), (208, 60), (255, 255, 255), -1)
        cv2.rectangle(img, (8, 44), (8 + bar, 60), TARGET, -1)
        cv2.rectangle(img, (8, 44), (208, 60), INFO, 2)
        for i, f in enumerate(reversed(fired)):
            label(img, f"FIRED {f}", (8, 70 + 28 * i), (0, 0, 190) if i == 0 else INFO, 0.6)
        cv2.imshow("Go2 Companion - gestures (Q to quit, L to re-lock)", img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("l"):
            tracker.lock_nearest_center(img.shape[1])
        if key == ord("p"):
            photos.start(t)
    recognizer.close()
    src.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
