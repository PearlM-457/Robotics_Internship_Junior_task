"""Camera + LiDAR target tracking: the camera says WHO, the LiDAR says WHERE.

A constant-velocity Kalman filter tracks the locked person in the robot frame. Each update:
  1. predict, compensating for the robot's own motion (ego velocity, odometry);
  2. if the camera sees the target: take the LiDAR candidate nearest to the camera's
     estimate (within gate_m) as the measurement (LiDAR ranges are more precise), else
     the camera estimate itself;
  3. if the camera does NOT see the target (e.g. beside the robot): take the LiDAR
     candidate nearest to the prediction (within gate_m) - this keeps side-following
     going outside the camera's 120 degree view;
  4. no measurement: coast; after lost_s without one, report nothing.
`source` tells which sensor updated last ("camera+lidar", "camera", "lidar").
"""

from __future__ import annotations

import math

import numpy as np

from companion.interfaces import Person
from companion.perception.lidar_people import Candidate


class TargetFusion:
    def __init__(
        self,
        gate_m: float = 0.7,
        lost_s: float = 1.0,
        q: float = 0.5,
        r_lidar: float = 0.05,
        r_camera: float = 0.25,
    ) -> None:
        self.gate, self.lost_s = gate_m, lost_s
        self.q, self.r_lidar, self.r_camera = q, r_lidar, r_camera
        self.x: np.ndarray | None = None  # [x, y, vx, vy] robot frame
        self.P = np.eye(4)
        self.t: float | None = None  # filter time
        self.t_meas: float | None = None  # last measurement time
        self.heading = 0.0
        self.track_id = 1
        self.source = ""

    def reset(self) -> None:
        self.x, self.t, self.t_meas, self.source = None, None, None, ""

    def _predict(self, t: float, ego: tuple[float, float, float]) -> None:
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        if self.x is None or dt == 0.0:
            return
        evx, evy, ew = ego  # robot moved: the world appears to move the other way
        x, y, vx, vy = self.x
        x, y = x + (vx - evx) * dt, y + (vy - evy) * dt
        a = -ew * dt
        c, s = math.cos(a), math.sin(a)
        self.x = np.array([c * x - s * y, s * x + c * y, c * vx - s * vy, s * vx + c * vy])
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = self.q * np.diag([dt**3 / 3, dt**3 / 3, dt, dt])
        self.P = F @ self.P @ F.T + Q

    def _correct(self, zx: float, zy: float, r: float, t: float) -> None:
        if self.x is None:
            self.x = np.array([zx, zy, 0.0, 0.0])
            self.P = np.diag([r, r, 1.0, 1.0])
        else:
            H = np.zeros((2, 4))
            H[0, 0] = H[1, 1] = 1.0
            S = H @ self.P @ H.T + r * np.eye(2)
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (np.array([zx, zy]) - H @ self.x)
            self.P = (np.eye(4) - K @ H) @ self.P
        self.t_meas = t

    @staticmethod
    def _same_direction(
        cands: list[Candidate], x: float, y: float, gate_deg: float = 8.0, max_extra_m: float = 1.0
    ) -> Candidate | None:
        """The nearest LiDAR candidate in the camera's direction (within gate_deg) and not
        more than max_extra_m beyond the camera's distance guess.

        Robot day 2026-12-18: with the person cut off at the top/bottom of the picture the
        camera distance was often 0.5-1 m off, so the distance gate missed the person and
        the LiDAR confirmed the target in only 5 % of the frames; the bearing is reliable.
        """
        b = math.atan2(y, x)
        far = math.hypot(x, y) + max_extra_m
        best, best_r = None, far
        for c in cands:
            r = math.hypot(c.x, c.y)
            db = abs(math.atan2(math.sin(math.atan2(c.y, c.x) - b), math.cos(math.atan2(c.y, c.x) - b)))
            if db <= math.radians(gate_deg) and r < best_r:
                best, best_r = c, r
        return best

    @staticmethod
    def _nearest(cands: list[Candidate], x: float, y: float, gate: float) -> Candidate | None:
        best, dist = None, gate
        for c in cands:
            d = math.hypot(c.x - x, c.y - y)
            if d < dist:
                best, dist = c, d
        return best

    def update(
        self,
        camera: Person | None,
        lidar: list[Candidate],
        t: float,
        ego: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Person | None:
        """One perception cycle. Returns the fused target, or None if lost."""
        self._predict(t, ego)
        if camera is not None:
            self.track_id = camera.track_id
            c = self._nearest(lidar, camera.x, camera.y, self.gate)
            if c is None:  # the camera's DISTANCE can be off (person cut off in the picture),
                c = self._same_direction(lidar, camera.x, camera.y)  # its DIRECTION is not
            if c is not None:
                self._correct(c.x, c.y, self.r_lidar, t)
                self.source = "camera+lidar"
            else:
                self._correct(camera.x, camera.y, self.r_camera, t)
                self.source = "camera"
            self.heading = camera.heading
        elif self.x is not None:
            c = self._nearest(lidar, self.x[0], self.x[1], self.gate)
            if c is not None:
                self._correct(c.x, c.y, self.r_lidar, t)
                self.source = "lidar"
        if self.x is None or self.t_meas is None or t - self.t_meas > self.lost_s:
            return None
        speed = math.hypot(self.x[2], self.x[3])
        if camera is None and speed > 0.15:  # walking: they face where they go
            self.heading = math.atan2(self.x[3], self.x[2])
        return Person(
            x=float(self.x[0]),
            y=float(self.x[1]),
            heading=self.heading,
            confidence=0.9 if camera is not None else 0.7,
            track_id=self.track_id,
            t=self.t_meas,
        )
