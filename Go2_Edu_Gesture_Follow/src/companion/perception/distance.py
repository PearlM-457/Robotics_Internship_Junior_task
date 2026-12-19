"""From a box in the image to a Person in the robot frame.

Distance: pinhole camera. A person of height H [m] at distance d [m] appears
h = f * H / d pixels tall, so d = K / h with K = f * H. f comes from the camera's
horizontal field of view; apps/calibrate_distance.py measures K directly instead
(stand at 1, 2, 3 m) and stores it in configs/calibration.yaml.

Bearing: angle of the box centre from the image centre (left = positive, robot frame).

Facing direction: from the shoulders. Seen from behind, a person's left shoulder is on
the image LEFT; seen from the front it is on the image RIGHT. The shoulder width
compared with the body height says how far they are turned. The nose tells left from
right when they are side-on. It is rough, so the follow controller smooths it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from companion.interfaces import Person
from companion.perception.detector import L_HIP, L_SHOULDER, NOSE, R_HIP, R_SHOULDER, Detection

SHOULDER_TO_HEIGHT = 0.23  # shoulder width / standing height, roughly, for adults
TORSO_TO_HEIGHT = 0.30  # shoulder-to-hip height / standing height, roughly, for adults
VIS_MIN = 0.5  # keypoint visibility needed to use it
EDGE_PX = 3  # a box this close to the top/bottom edge is cut off
CLIPPED_NO_KEYPOINTS_M = 0.9  # cut off and no shoulders/hips: assume close (robot won't approach)


def is_clipped(det: Detection, image_height: int | None) -> bool:
    """The person's box touches the top or bottom of the picture: head or feet are cut off,
    so the box height says nothing about the distance."""
    if not image_height:
        return False
    return det.box[1] <= EDGE_PX or det.box[3] >= image_height - EDGE_PX


def focal_px(image_width: int, hfov_deg: float) -> float:
    """Focal length in pixels from the horizontal field of view."""
    return (image_width / 2) / math.tan(math.radians(hfov_deg) / 2)


def load_k(source: str, path: Path) -> float | None:
    """Calibrated K for a source ("webcam" / "go2") from configs/calibration.yaml, if any."""
    if not path.is_file():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    value = (data.get(source) or {}).get("k")
    return float(value) if value else None


def fit_k(samples: list[tuple[float, float]]) -> float:
    """Least-squares K from (true distance [m], box height [px]) pairs: d = K / h."""
    inv_h = np.array([1.0 / h for _, h in samples])
    d = np.array([dist for dist, _ in samples])
    return float(inv_h @ d / (inv_h @ inv_h))


def facing_angle(det: Detection) -> float | None:
    """Person's facing direction relative to the line of sight [rad], or None if unsure.

    0 = facing away from the camera (walking away), pi = facing the camera,
    +pi/2 = facing the camera's left.
    """
    k = det.keypoints
    if k[L_SHOULDER, 2] < VIS_MIN or k[R_SHOULDER, 2] < VIS_MIN:
        return None
    dx = k[L_SHOULDER, 0] - k[R_SHOULDER, 0]  # >0: left shoulder on image right -> facing camera
    hips_ok = k[L_HIP, 2] >= VIS_MIN and k[R_HIP, 2] >= VIS_MIN
    body_h = det.height
    if hips_ok:
        body_h = max(body_h, 2.2 * abs((k[L_HIP, 1] + k[R_HIP, 1]) / 2 - k[L_SHOULDER, 1]))
    ratio = float(np.clip(dx / (SHOULDER_TO_HEIGHT * body_h), -1.0, 1.0))
    phi = math.acos(-ratio)  # 0 (away) .. pi (towards camera)
    if k[NOSE, 2] >= VIS_MIN and abs(ratio) < 0.9:  # side-on: which side?
        mid = (k[L_SHOULDER, 0] + k[R_SHOULDER, 0]) / 2
        if k[NOSE, 0] > mid:  # nose to image right = facing the camera's right
            phi = -phi
    return phi


class PersonEstimator:
    """Detection -> Person (robot frame) for one camera."""

    def __init__(
        self,
        image_width: int,
        hfov_deg: float,
        person_height_m: float,
        camera_x_m: float = 0.0,
        k: float | None = None,
        image_height: int | None = None,
    ) -> None:
        self.width = image_width
        self.height = image_height
        self.f = focal_px(image_width, hfov_deg)
        self.k = k if k is not None else self.f * person_height_m
        self.camera_x = camera_x_m
        self.clipped = False  # the last distance came from the cut-off fallback

    def distance(self, det: Detection) -> float:
        """From the box height; if the box is cut off at the top or bottom (camera low, person
        close), from the torso length or shoulder width instead, taking the NEARER estimate
        (a turned body makes shoulders look narrow = too far). Nothing usable: assume close."""
        by_height = self.k / max(det.height, 1.0)
        self.clipped = is_clipped(det, self.height)
        if not self.clipped:
            return by_height
        k = det.keypoints
        guesses = [by_height]  # cut off: an over-estimate, kept only as an upper bound
        sh = k[L_SHOULDER, 2] >= VIS_MIN and k[R_SHOULDER, 2] >= VIS_MIN
        hips = k[L_HIP, 2] >= VIS_MIN and k[R_HIP, 2] >= VIS_MIN
        if sh and hips:
            torso = abs((k[L_HIP, 1] + k[R_HIP, 1]) / 2 - (k[L_SHOULDER, 1] + k[R_SHOULDER, 1]) / 2)
            if torso > 5:
                guesses.append(self.k * TORSO_TO_HEIGHT / torso)
        if sh:
            width = abs(k[L_SHOULDER, 0] - k[R_SHOULDER, 0])
            if width > 5:
                guesses.append(self.k * SHOULDER_TO_HEIGHT / width)
        if len(guesses) == 1:
            return min(by_height, CLIPPED_NO_KEYPOINTS_M)
        return min(guesses)

    def bearing(self, det: Detection) -> float:
        """Angle to the person, robot frame: left positive [rad]."""
        return -math.atan2(det.center[0] - self.width / 2, self.f)

    def person(self, det: Detection, track_id: int, t: float) -> Person:
        d, b = self.distance(det), self.bearing(det)
        x, y = self.camera_x + d * math.cos(b), d * math.sin(b)
        phi = facing_angle(det)
        heading = b if phi is None else math.atan2(math.sin(b + phi), math.cos(b + phi))
        return Person(x=x, y=y, heading=heading, confidence=det.score, track_id=track_id, t=t)
