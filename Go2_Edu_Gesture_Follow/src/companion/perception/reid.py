"""Re-identification: find the locked person again after they were lost (occlusion,
someone crossing, leaving the view).

Lightweight on purpose (no PyTorch): the "appearance" of a person is the colour
histogram (hue x saturation) of their upper body and of their lower body. The gallery is
updated slowly, only on confident frames, so one bad frame can't spoil it. After the
target track is lost, every new track is compared; above `threshold` it is re-locked.
Weakness: two people in similar clothes look alike. A learned re-ID model (OSNet as ONNX)
can replace `appearance()` later without changing the rest.
"""

from __future__ import annotations

import cv2
import numpy as np

from companion.perception.detector import Detection

BINS = (16, 4)  # hue, saturation: fine hue (colour), coarse saturation (lighting)


def _hist(img_bgr: np.ndarray) -> np.ndarray | None:
    if img_bgr.size == 0 or min(img_bgr.shape[:2]) < 4:
        return None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 30, 30), (180, 255, 255))  # ignore grey/black/white-ish
    h = cv2.calcHist([hsv], [0, 1], mask, list(BINS), [0, 180, 0, 256])
    total = float(h.sum())
    if total < 20:  # mostly grey: use a brightness histogram instead
        h = cv2.calcHist([hsv], [2], None, [BINS[0] * BINS[1]], [0, 256]).reshape(BINS)
        total = float(h.sum())
    h = cv2.GaussianBlur(h / max(total, 1e-6), (7, 7), 1.5)  # neighbouring shades count too
    return (h / max(float(h.sum()), 1e-6)).astype(np.float32)


def appearance(img_bgr: np.ndarray, det: Detection) -> np.ndarray | None:
    """Upper-body and lower-body colour histograms, stacked (2 x 16 x 4)."""
    x1, y1, x2, y2 = (int(round(v)) for v in det.box)
    h, w = img_bgr.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    bh = y2 - y1
    if bh < 20 or x2 - x1 < 8:
        return None
    mx = (x2 - x1) // 6  # stay inside the body
    upper = img_bgr[y1 + int(0.2 * bh) : y1 + int(0.5 * bh), x1 + mx : x2 - mx]
    lower = img_bgr[y1 + int(0.55 * bh) : y1 + int(0.9 * bh), x1 + mx : x2 - mx]
    hu, hl = _hist(upper), _hist(lower)
    if hu is None or hl is None:
        return None
    return np.stack([hu, hl])


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 = identical colours, 0 = nothing in common (mean Bhattacharyya over both parts)."""
    d = [cv2.compareHist(a[i], b[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(2)]
    return float(1.0 - np.mean(d))


class Gallery:
    """Slowly updated appearance of the locked target."""

    def __init__(self, threshold: float = 0.5, rate: float = 0.1, min_score: float = 0.6) -> None:
        self.threshold, self.rate, self.min_score = threshold, rate, min_score
        self.model: np.ndarray | None = None

    def reset(self) -> None:
        self.model = None

    def update(self, img_bgr: np.ndarray, det: Detection) -> None:
        if det.score < self.min_score:
            return
        a = appearance(img_bgr, det)
        if a is None:
            return
        self.model = a if self.model is None else (1 - self.rate) * self.model + self.rate * a

    def score(self, img_bgr: np.ndarray, det: Detection) -> float:
        if self.model is None:
            return 0.0
        a = appearance(img_bgr, det)
        return 0.0 if a is None else similarity(self.model, a)

    def best_match(self, img_bgr: np.ndarray, candidates: list) -> tuple[int | None, float]:
        """Among (track_id, Detection) pairs, the best match above threshold."""
        best_id, best = None, self.threshold
        for tid, det in candidates:
            s = self.score(img_bgr, det)
            if s > best:
                best_id, best = tid, s
        return best_id, (best if best_id is not None else 0.0)
