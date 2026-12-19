"""Hand shapes MediaPipe's pretrained model doesn't know (Unitree-app style gestures).

Two tools, both working on MediaPipe's 21 hand points (pixels, image y down):

* Rules for the two-hand signs:
    greet(hands)       palms pressed together, fingers up (Unitree "Greet")
    two_palms(hands)   both open palms side by side, apart ("back up")
    photograph(hands)  a finger frame: two "L" hands (thumb + index at a right angle)
                       at opposite corners (Unitree "Photograph")
* HandShapeClassifier: a small model trained on YOUR recorded hand points
  (apps/record_hand_shapes.py -> apps/train_hand_shapes.py). Used for "forward"
  (Unitree's bent hand), which is too subtle for a hand-written rule.

Hand points: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20
(MCP knuckle, PIP, DIP, TIP for each finger).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

WRIST, THUMB_IP, THUMB_TIP = 0, 3, 4
MCP = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
PIP = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
TIP = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}


def _p(h, i) -> np.ndarray:
    return np.asarray(h[i], dtype=float)[:2]


def _d(a, b) -> float:
    return float(np.hypot(*(np.asarray(a, float)[:2] - np.asarray(b, float)[:2])))


def hand_size(h) -> float:
    """Wrist to middle knuckle [px]: the unit every rule is measured in."""
    return max(_d(h[WRIST], h[MCP["middle"]]), 1e-6)


def finger_extended(h, finger: str) -> bool:
    """Tip clearly further from the wrist than the middle joint: a straight finger."""
    return _d(h[WRIST], h[TIP[finger]]) > 1.15 * _d(h[WRIST], h[PIP[finger]])


def finger_curled(h, finger: str) -> bool:
    return _d(h[WRIST], h[TIP[finger]]) < 1.05 * _d(h[WRIST], h[PIP[finger]])


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def l_shape(h) -> bool:
    """One hand making an "L": index straight, thumb out at ~90 deg, other fingers curled."""
    if not finger_extended(h, "index"):
        return False
    if not all(finger_curled(h, f) for f in ("middle", "ring", "pinky")):
        return False
    s = hand_size(h)
    if _d(h[THUMB_TIP], h[MCP["index"]]) < 0.6 * s:  # thumb tucked in, not out
        return False
    thumb = _p(h, THUMB_TIP) - _p(h, 2)
    index = _p(h, TIP["index"]) - _p(h, MCP["index"])
    return 50.0 <= _angle_deg(thumb, index) <= 130.0


def photograph(hands: list) -> bool:
    """Two "L" hands at opposite corners of a frame (apart sideways AND up/down)."""
    if len(hands) < 2:
        return False
    a, b = hands[0], hands[1]
    if not (l_shape(a) and l_shape(b)):
        return False
    s = (hand_size(a) + hand_size(b)) / 2
    ca, cb = np.mean(np.asarray(a, float)[:, :2], 0), np.mean(np.asarray(b, float)[:, :2], 0)
    dx, dy = abs(ca[0] - cb[0]), abs(ca[1] - cb[1])
    return dx > 1.0 * s and dy > 0.4 * s


def greet(hands: list) -> bool:
    """Palms pressed together, fingers pointing up (prayer / "namaste")."""
    if len(hands) < 2:
        return False
    a, b = hands[0], hands[1]
    s = (hand_size(a) + hand_size(b)) / 2
    if _d(a[WRIST], b[WRIST]) > 1.2 * s:  # wrists together
        return False
    if _d(a[TIP["index"]], b[TIP["index"]]) > 0.6 * s:  # fingertips together
        return False
    if _d(a[TIP["middle"]], b[TIP["middle"]]) > 0.6 * s:
        return False
    for h in (a, b):  # fingers straight and pointing up (image y grows downwards)
        if not (finger_extended(h, "index") and finger_extended(h, "middle")):
            return False
        if _p(h, TIP["middle"])[1] > _p(h, WRIST)[1] - 0.8 * s:
            return False
    return True


def open_palm_up(h) -> bool:
    """All four fingers straight and pointing up: a "stop" hand (thumb anywhere)."""
    if not all(finger_extended(h, f) for f in ("index", "middle", "ring", "pinky")):
        return False
    s = hand_size(h)
    return _p(h, TIP["middle"])[1] < _p(h, WRIST)[1] - 0.8 * s  # image y grows downwards


def two_palms(hands: list) -> bool:
    """Both hands open, fingers up, side by side and apart ("back up, give me space")."""
    if len(hands) < 2:
        return False
    a, b = hands[0], hands[1]
    if not (open_palm_up(a) and open_palm_up(b)):
        return False
    s = (hand_size(a) + hand_size(b)) / 2
    (ax, ay), (bx, by) = _p(a, WRIST), _p(b, WRIST)
    return abs(ax - bx) > 1.5 * s and abs(ay - by) < 1.0 * s  # apart sideways, same height


# ---------------------------------------------------------------- learned shapes


def features(h, mirror: bool = False) -> np.ndarray:
    """Position-, size- (and optionally left/right-) independent description of one hand.

    42 numbers: the 21 points relative to the wrist, divided by the hand size,
    plus 5 fingertip-to-wrist distances. mirror=True flips left/right, so one model
    covers both hands.
    """
    pts = np.asarray(h, dtype=float)[:, :2]
    rel = (pts - pts[WRIST]) / hand_size(h)
    if mirror:
        rel[:, 0] = -rel[:, 0]
    tips = np.linalg.norm(rel[[THUMB_TIP, 8, 12, 16, 20]], axis=1)
    return np.concatenate([rel.ravel(), tips])


class HandShapeClassifier:
    """Softmax regression on features(): small, fast, trained in seconds, numpy only."""

    def __init__(self, labels: list[str], w: np.ndarray, b: np.ndarray,
                 mean: np.ndarray, std: np.ndarray) -> None:  # fmt: skip
        self.labels, self.w, self.b, self.mean, self.std = list(labels), w, b, mean, std

    # -------------------------------------------------------------- use

    def probabilities(self, h) -> np.ndarray:
        """Probability of each label for one hand (best of the hand and its mirror)."""
        x = np.stack([features(h), features(h, mirror=True)])
        p = _softmax(((x - self.mean) / self.std) @ self.w + self.b)
        return p[int(np.argmax(p.max(1)))]

    def predict(self, h) -> tuple[str, float]:
        p = self.probabilities(h)
        i = int(np.argmax(p))
        return self.labels[i], float(p[i])

    # -------------------------------------------------------------- train / save

    @classmethod
    def train(cls, x: np.ndarray, y: np.ndarray, labels: list[str], epochs: int = 600,
              lr: float = 0.5, l2: float = 1e-3, seed: int = 0) -> HandShapeClassifier:  # fmt: skip
        """x: N x F features, y: N label indices. Full-batch gradient descent."""
        rng = np.random.default_rng(seed)
        mean, std = x.mean(0), x.std(0) + 1e-6
        xs = (x - mean) / std
        k = len(labels)
        w = rng.normal(0, 0.01, (x.shape[1], k))
        b = np.zeros(k)
        onehot = np.eye(k)[y]
        weights = 1.0 / np.bincount(y, minlength=k).clip(min=1)[y]  # balance the classes
        weights = weights / weights.sum()
        for _ in range(epochs):
            p = _softmax(xs @ w + b)
            g = (p - onehot) * weights[:, None]
            w -= lr * (xs.T @ g + l2 * w)
            b -= lr * g.sum(0)
        return cls(labels, w, b, mean, std)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, labels=np.array(self.labels), w=self.w, b=self.b,
                 mean=self.mean, std=self.std)  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> HandShapeClassifier | None:
        """The trained model, or None (with a log line) if it hasn't been trained yet."""
        if not Path(path).is_file():
            log.warning(
                "no hand-shape model at %s: 'forward' is off until you train one "
                "(apps/record_hand_shapes.py, then apps/train_hand_shapes.py)",
                path,
            )
            return None
        z = np.load(path)
        return cls([str(s) for s in z["labels"]], z["w"], z["b"], z["mean"], z["std"])


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
