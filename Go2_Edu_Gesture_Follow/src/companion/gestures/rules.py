"""Gestures that MediaPipe's pretrained model doesn't know, detected with simple rules.

* heart(hands):   both hands form a heart: index fingertips touch, thumb tips touch,
                  index tips above the thumb tips (MediaPipe hand landmarks).
* crossed_arms(det): forearms crossed in front of the chest: each wrist is on the side
                  of the OTHER shoulder, between shoulder and hip height (YOLO keypoints).
                  Works whether the person faces the camera or not.
* DanceDetector:  both wrists above the shoulders AND moving side to side for ~2 s.
* hand_side(det, wrist_xy): which of the person's hands (anatomical left/right) a
                  MediaPipe hand belongs to: the nearer YOLO wrist. Not fooled by
                  mirror images or by which way the person faces.
If these rules turn out unreliable, the upgrade path is training a custom gesture model
with MediaPipe Model Maker on our own photos (docs/gestures.md).
"""

from __future__ import annotations

import math
from collections import deque

from companion.perception.detector import Detection

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
VIS = 0.5
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9


def _d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def heart(hands: list[list[tuple[float, float]]]) -> bool:
    """True if two hands (21 landmarks each, pixels) make a heart shape."""
    if len(hands) < 2:
        return False
    h1, h2 = hands[0], hands[1]
    size = (_d(h1[WRIST], h1[MIDDLE_MCP]) + _d(h2[WRIST], h2[MIDDLE_MCP])) / 2
    if size < 5:
        return False
    index_touch = _d(h1[INDEX_TIP], h2[INDEX_TIP]) < 0.45 * size
    thumb_touch = _d(h1[THUMB_TIP], h2[THUMB_TIP]) < 0.45 * size
    index_above = (h1[INDEX_TIP][1] + h2[INDEX_TIP][1]) / 2 < (
        h1[THUMB_TIP][1] + h2[THUMB_TIP][1]
    ) / 2 - 0.3 * size  # image y grows downwards
    return index_touch and thumb_touch and index_above


FORWARD_OVER_PALM = 0.9  # model certainty needed to read MediaPipe's "Open_Palm" as Forward
CROSS_VIS = 0.3  # crossed wrists hide behind the forearms: accept less sure keypoints


def crossed_arms(det: Detection) -> bool:
    """Forearms crossed in front of the chest: each wrist on the other shoulder's side.

    Accepts less sure wrist keypoints (CROSS_VIS), because crossed wrists hide behind
    the forearms. A looser "folded arms" match (_folded) caused accidental pauses in
    live tests (hands passing the chest between gestures), so it is not used.
    """
    return _crossed_strict(det)  # _folded() was too loose in live tests: kept for reference


def _folded(det: Detection) -> bool:
    k = det.keypoints
    if min(k[L_SH, 2], k[R_SH, 2]) < VIS or min(k[i, 2] for i in (L_EL, R_EL)) < CROSS_VIS:
        return False
    if min(k[L_WR, 2], k[R_WR, 2]) < CROSS_VIS:
        return False
    mid = (k[L_SH, 0] + k[R_SH, 0]) / 2
    width = abs(k[L_SH, 0] - k[R_SH, 0])
    if width < 5:
        return False
    sh_y = (k[L_SH, 1] + k[R_SH, 1]) / 2
    for wr, el in ((L_WR, L_EL), (R_WR, R_EL)):
        if abs(k[wr, 0] - mid) > 0.55 * width:  # hand near the middle of the body
            return False
        if not (sh_y + 0.1 * width < k[wr, 1] < sh_y + 1.6 * width):  # at chest height
            return False
        if abs(k[wr, 1] - k[el, 1]) > 0.6 * width:  # forearm roughly flat, not upright
            return False
        if abs(k[el, 0] - mid) < 0.6 * width:  # elbow out to the side
            return False
    return True


def _crossed_strict(det: Detection) -> bool:
    k = det.keypoints
    if min(k[L_SH, 2], k[R_SH, 2]) < VIS or min(k[L_WR, 2], k[R_WR, 2]) < CROSS_VIS:
        return False
    mid = (k[L_SH, 0] + k[R_SH, 0]) / 2
    width = abs(k[L_SH, 0] - k[R_SH, 0])
    if width < 5:
        return False
    # each wrist on the other shoulder's side of the body centre
    l_on_right = (k[L_WR, 0] - mid) * (k[R_SH, 0] - mid) > 0
    r_on_left = (k[R_WR, 0] - mid) * (k[L_SH, 0] - mid) > 0
    near = abs(k[L_WR, 0] - mid) < 1.2 * width and abs(k[R_WR, 0] - mid) < 1.2 * width
    sh_y = (k[L_SH, 1] + k[R_SH, 1]) / 2
    hip_y = (
        (k[L_HIP, 1] + k[R_HIP, 1]) / 2
        if min(k[L_HIP, 2], k[R_HIP, 2]) >= VIS
        else (sh_y + 0.35 * det.height)
    )
    chest = all(sh_y - 0.05 * det.height < k[w, 1] < hip_y for w in (L_WR, R_WR))
    return l_on_right and r_on_left and near and chest


def two_palms_body(det: Detection) -> str | None:
    """Two-palms sign from the BODY skeleton (works from far away, where hands look tiny).

    None if it matches, else a short reason (shown in the gesture demo). Both forearms up
    (wrists above elbows), wrists between chest and shoulder height (hands above = the
    dance), level with each other,
    apart at least a shoulder width, not crossed.
    """
    k = det.keypoints
    if (
        min(k[i, 2] for i in (L_SH, R_SH)) < VIS
        or min(k[i, 2] for i in (L_EL, R_EL, L_WR, R_WR)) < CROSS_VIS
    ):  # arms pointing at the camera get less sure keypoints
        return "need both arms visible"
    h = max(det.height, 1.0)
    sh_y = (k[L_SH, 1] + k[R_SH, 1]) / 2
    for wr, el in ((L_WR, L_EL), (R_WR, R_EL)):
        if k[wr, 1] > k[el, 1] + 0.05 * h:  # pushing forward: hands level with or above elbows
            return "raise both hands (not below the elbows)"
        if not (sh_y - 0.02 * h < k[wr, 1] < sh_y + 0.22 * h):  # above = dance zone
            return "hands at chest-to-shoulder height (not above)"
    if abs(k[L_WR, 1] - k[R_WR, 1]) > 0.1 * h:
        return "hands level with each other"
    width = abs(k[L_SH, 0] - k[R_SH, 0])
    mid = (k[L_SH, 0] + k[R_SH, 0]) / 2
    if (k[L_WR, 0] - mid) * (k[L_SH, 0] - mid) < 0:  # left wrist on the right side: crossed
        return "don't cross the arms"
    if abs(k[L_WR, 0] - k[R_WR, 0]) < 0.6 * width:
        return "hands further apart"
    return None


SIDE_VIS = 0.2  # raised hands near the face often get unsure wrist keypoints: still use them


def hand_side(det: Detection, wrist_xy: tuple[float, float]) -> str | None:
    """'left' / 'right': which of the person's own hands is at wrist_xy (pixels).

    1. The nearer skeleton wrist (even a less sure one), if clearly nearer than the other.
    2. Otherwise: which side of the body the hand is on, from the shoulders (works whether
       the person faces the camera or not, because the shoulders are labelled too).
    """
    k = det.keypoints
    d = {}
    for idx, name in ((L_WR, "left"), (R_WR, "right")):
        if k[idx, 2] >= SIDE_VIS:
            d[name] = _d(wrist_xy, k[idx, :2])
    limit = 0.25 * det.height
    if d:
        name = min(d, key=d.get)
        other = d.get("right" if name == "left" else "left")
        if d[name] < limit and (other is None or d[name] < 0.7 * other):
            return name
    if min(k[L_SH, 2], k[R_SH, 2]) < SIDE_VIS:
        return None
    mid = (k[L_SH, 0] + k[R_SH, 0]) / 2
    width = abs(k[L_SH, 0] - k[R_SH, 0])
    if width < 5 or abs(wrist_xy[0] - mid) < 0.15 * width:  # in front of the middle: unsure
        return None
    if abs(wrist_xy[0] - mid) > 2.0 * width:  # out of this person's reach: someone else's
        return None
    left_side = (k[L_SH, 0] - mid) * (wrist_xy[0] - mid) > 0
    return "left" if left_side else "right"


class DanceDetector:
    """Both hands above the shoulders and swinging side to side for `window_s` seconds."""

    def __init__(self, window_s: float = 2.0, min_swings: int = 2) -> None:
        self.window_s, self.min_swings = window_s, min_swings
        self._hist: deque[tuple[float, float]] = deque()  # (t, mean wrist x / body height)

    def reset(self) -> None:
        self._hist.clear()

    def update(self, det: Detection | None, t: float) -> bool:
        if det is None:
            self.reset()
            return False
        k = det.keypoints
        ok = min(k[L_SH, 2], k[R_SH, 2], k[L_WR, 2], k[R_WR, 2]) >= VIS
        sh_y = min(k[L_SH, 1], k[R_SH, 1])
        if not ok or k[L_WR, 1] > sh_y or k[R_WR, 1] > sh_y:  # hands not up
            self.reset()
            return False
        self._hist.append((t, (k[L_WR, 0] + k[R_WR, 0]) / 2 / max(det.height, 1.0)))
        while self._hist and t - self._hist[0][0] > self.window_s:
            self._hist.popleft()
        if not self._hist or t - self._hist[0][0] < 0.8 * self.window_s:
            return False
        xs = [x for _, x in self._hist]
        if max(xs) - min(xs) < 0.06:  # barely moving
            return False
        swings, direction = 0, 0
        for a, b in zip(xs, xs[1:], strict=False):
            step = b - a
            if abs(step) < 0.004:
                continue
            new = 1 if step > 0 else -1
            if direction and new != direction:
                swings += 1
            direction = new
        return swings >= self.min_swings


def read_gesture(recognizer, img, t: float, det, dance: DanceDetector, only_target: bool = True,
                 shapes=None, shape_min_prob: float = 0.8):  # fmt: skip
    """The raw gesture this frame, in priority order:
    crossed arms > photo frame > greet > heart > two palms (hands or body) > dance > arm out >
    open palm (stop always wins) > other MediaPipe hand gestures > "forward" (our model).

    det: the boss's Detection, or None. recognizer: GestureRecognizer or None.
    shapes: HandShapeClassifier or None (then "forward" is off).
    Returns (name or None, score, GestureResult). "Victory" becomes "Victory_left" or
    "Victory_right" depending on which of the person's hands made it.
    """
    from companion.gestures.hand_shapes import (  # here: no import cycle
        greet,
        l_shape,
        open_palm_up,
        photograph,
        two_palms,
    )
    from companion.gestures.recognizer import GestureResult, arm_out

    if det is not None and crossed_arms(det):
        return "crossed_arms", 1.0, GestureResult("crossed_arms", 1.0)
    res = GestureResult(None, 0.0)
    if recognizer is not None:
        res = recognizer(img, t, det.box if (only_target and det is not None) else None)
    if res.hands and photograph(res.hands):
        return "photograph", 1.0, res
    if res.hands and greet(res.hands):
        return "greet", 1.0, res
    if res.hands and heart(res.hands):
        return "heart", 1.0, res
    hands = res.hands or []
    if (hands and two_palms(hands)) or (  # both hands seen as open palms, or...
        det is not None
        and two_palms_body(det) is None  # ...the body says so (far away, tiny hands)
        and not any(l_shape(h) for h in hands)  # not a photo frame
        and not greet(hands)
    ):
        return "two_palms", 1.0, res
    if dance.update(det, t):
        return "dance", 1.0, res
    if det is not None and (out := arm_out(det)):
        return out, 1.0, res
    name = res.name
    # Our Forward model. MediaPipe has no Forward and often calls the bent hand an
    # "Open_Palm". A real stop palm (straight fingers pointing up) is never Forward, so stop
    # still wins for it; a palm-looking hand that isn't upright counts as Forward only when
    # our model is very sure (FORWARD_OVER_PALM).
    if name in (None, "Open_Palm") and shapes is not None and res.hands:
        need = shape_min_prob if name is None else max(shape_min_prob, FORWARD_OVER_PALM)
        for h in res.hands:
            if open_palm_up(h):  # straight fingers pointing up = a stop palm, never forward
                continue
            label, prob = shapes.predict(h)
            if label == "forward" and prob >= need:
                return "forward", prob, res
    if name == "Victory":
        side = hand_side(det, res.landmarks[0]) if det is not None and res.landmarks else None
        # unknown side: shown on screen, but not in the mapping, so it never fires
        name = f"Victory_{side}" if side else "Victory_which_hand?"
    return name, (res.score if name else 0.0), res
