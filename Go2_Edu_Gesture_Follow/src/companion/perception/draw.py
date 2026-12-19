"""Drawing helpers for camera windows: strong colours, text on a solid background."""

from __future__ import annotations

import cv2
import numpy as np

TARGET = (0, 110, 230)  # dark orange (BGR)
OTHER = (70, 70, 70)  # dark grey
INFO = (40, 40, 40)  # near black, for status lines
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    color=INFO,
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """White text on a solid strip of `color`; org = top-left corner of the strip."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - w - 6))
    y = max(0, min(y, img.shape[0] - h - base - 6))
    cv2.rectangle(img, (x, y), (x + w + 6, y + h + base + 6), color, -1)
    cv2.putText(img, text, (x + 3, y + h + 3), FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)
