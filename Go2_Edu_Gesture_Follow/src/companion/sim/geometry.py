"""Small 2D geometry helpers. Units: metres, radians. Yaw is counter-clockwise from +x."""

from __future__ import annotations

import math
from dataclasses import dataclass


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Pose2D:
    """Position (x, y) [m] and heading yaw [rad] in the world frame."""

    x: float
    y: float
    yaw: float

    def to_local(self, x: float, y: float) -> tuple[float, float]:
        """Express a world point in this pose's own frame (x forward, y left)."""
        dx, dy = x - self.x, y - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def to_world(self, lx: float, ly: float) -> tuple[float, float]:
        """Express a point given in this pose's frame in the world frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * lx - s * ly, self.y + s * lx + c * ly

    def moved(self, distance: float) -> Pose2D:
        """The pose after walking `distance` straight ahead."""
        return Pose2D(
            self.x + distance * math.cos(self.yaw),
            self.y + distance * math.sin(self.yaw),
            self.yaw,
        )
