"""Hand gestures with MediaPipe Gesture Recognizer, plus "arm out" from body keypoints.

MediaPipe (pretrained, data/models/gesture_recognizer.task) recognises: None, Closed_Fist,
Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou.
When a target person is locked, only the region around their box is searched, so other
people's hands are ignored.

arm_out(): from YOLO pose keypoints, a straight arm held out sideways at shoulder height
-> "arm_out_left" / "arm_out_right" (the person's own left/right arm).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from companion.perception.detector import Detection

log = logging.getLogger(__name__)

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
VIS = 0.5
ARM_VIS = 0.3  # arm keypoints near the picture's edge are less sure


@dataclass(frozen=True)
class GestureResult:
    """Best gesture in one frame."""

    name: str | None  # e.g. "Open_Palm"; None if no hand / no gesture
    score: float
    landmarks: list | None = None  # best hand's landmarks in full-image pixels, for drawing
    hands: list | None = None  # all hands found (21 landmarks each, pixels): heart rule


def arm_out(det: Detection) -> str | None:
    """'arm_out_left' / 'arm_out_right' if one arm is held straight out sideways."""
    return arm_out_check(det)[0]


def arm_out_check(det: Detection) -> tuple[str | None, str]:
    """(gesture or None, reason) for one arm held out sideways at shoulder height.

    Measured against the shoulder width, so it works whether the whole body or only the
    upper body is in the picture. The reason is shown in the gesture demo.
    """
    k = det.keypoints
    if min(k[L_SH, 2], k[R_SH, 2]) < VIS:
        return None, "arm out: shoulders not visible"
    width = max(abs(k[L_SH, 0] - k[R_SH, 0]), 1.0)
    why = "arm out: whole arm must be in the picture"
    for name, sh, el, wr in (("arm_out_left", L_SH, L_EL, L_WR),
                             ("arm_out_right", R_SH, R_EL, R_WR)):  # fmt: skip
        if k[el, 2] < ARM_VIS:
            continue
        if k[wr, 2] < ARM_VIS:  # hand out of the picture: judge by the upper arm alone
            out = abs(k[el, 0] - k[sh, 0]) >= 0.8 * width
            flat = abs(k[el, 1] - k[sh, 1]) <= 0.35 * width
            if out and flat:
                return name, ""
            why = "arm out: whole arm must be in the picture"
            continue
        reach = abs(k[wr, 0] - k[sh, 0])
        level = abs(k[wr, 1] - k[sh, 1])
        elbow_level = abs(k[el, 1] - k[sh, 1])
        if reach < 1.1 * width:
            why = "arm out: stretch the arm further out"
        elif level > 0.6 * width or elbow_level > 0.5 * width:
            why = "arm out: keep the arm at shoulder height"
        else:
            return name, ""
    return None, why


class GestureRecognizer:
    """MediaPipe Gesture Recognizer in VIDEO mode (call with increasing timestamps)."""

    def __init__(self, model_path: Path, num_hands: int = 2) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"{model_path} missing: run `python apps/setup_models.py`")
        self._mp = mp
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
        )
        self._rec = vision.GestureRecognizer.create_from_options(options)
        self._last_ms = -1

    def __call__(
        self, image_bgr: np.ndarray, t: float, roi: tuple[float, float, float, float] | None = None
    ) -> GestureResult:
        """Recognise in the whole image, or only inside roi = (x1, y1, x2, y2) pixels."""
        h, w = image_bgr.shape[:2]
        x0, y0 = 0, 0
        img = image_bgr
        if roi is not None:  # widen the person's box: hands stick out, raised hands most
            x1, y1, x2, y2 = roi
            bw, bh = x2 - x1, y2 - y1
            mx, my_up, my_down = 0.35 * bw, 0.35 * bh, 0.1 * bh
            x0, y0 = int(max(0, x1 - mx)), int(max(0, y1 - my_up))
            x3, y3 = int(min(w, x2 + mx)), int(min(h, y2 + my_down))
            if x3 - x0 < 32 or y3 - y0 < 32:
                return GestureResult(None, 0.0)
            img = image_bgr[y0:y3, x0:x3]
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        ms = max(int(t * 1000), self._last_ms + 1)  # MediaPipe needs increasing timestamps
        self._last_ms = ms
        res = self._rec.recognize_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ms
        )
        ih, iw = img.shape[:2]
        hands = [[(x0 + p.x * iw, y0 + p.y * ih) for p in lms] for lms in res.hand_landmarks]
        name, score, pts = None, 0.0, None
        for gestures, hand in zip(res.gestures, hands, strict=False):
            if not gestures:
                continue
            g = gestures[0]
            if g.category_name in ("None", "") or g.score <= score:
                continue
            name, score, pts = g.category_name, float(g.score), hand
        return GestureResult(name, score, pts or (hands[0] if hands else None), hands)

    def close(self) -> None:
        self._rec.close()
