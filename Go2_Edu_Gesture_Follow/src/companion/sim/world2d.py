"""A small top-down world: one target person, optional other people, and a Go2.

The Go2 is modelled as a holonomic body (it can walk forward, sideways and turn at the
same time, like sport mode). Two things make it behave a bit like the real robot:
  * a command delay: a command only starts to act cmd_delay_s after it is sent;
  * a first-order lag: the body speed moves towards the commanded speed with time
    constant robot_tau_s, so it can't jump to a new speed instantly.

The world also acts as a fake camera (perceive()): it reports the target person in the
robot frame, with noise, delay, random dropouts, a limited field of view and range, and
occlusion by other people or by scripted occlusion windows. That shows why the camera
alone can't keep a person who is *beside* the robot.
"""

from __future__ import annotations

import logging
import math
import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from companion.config import SimConfig
from companion.interfaces import Person, VelocityCmd
from companion.sim.geometry import Pose2D, wrap_angle
from companion.sim.scenarios import Scenario

log = logging.getLogger(__name__)

PERSON_RADIUS_M = 0.25  # used for occlusion by other people
TARGET_TRACK_ID = 1


@dataclass(frozen=True)
class Snapshot:
    """The true state of the world at one moment (kept for delayed perception)."""

    t: float
    robot: Pose2D
    person: Pose2D
    others: tuple[Pose2D, ...]


class World2D:
    """Fixed-step 2D world. Call step() to advance by dt seconds."""

    def __init__(self, scenario: Scenario, sim: SimConfig, fov_deg: float, seed: int = 0) -> None:
        self.scenario = scenario
        self.cfg = sim
        self.dt = sim.dt
        self.half_fov = math.radians(fov_deg) / 2
        self.rng = random.Random(seed)

        self.t = 0.0
        self.robot = scenario.robot_start
        self.vel = (0.0, 0.0, 0.0)  # actual body speed (vx, vy, vyaw) in the robot frame
        self.sitting = False
        self.trick: tuple[str, float] | None = None  # (name, until t) while a trick runs
        self._target = VelocityCmd(0.0, 0.0, 0.0, 0.0)  # command currently acting
        self._pending: deque[tuple[float, VelocityCmd]] = deque()  # (time it acts, cmd)
        keep = int(math.ceil(sim.perception.delay_s / sim.dt)) + 3
        self._history: deque[Snapshot] = deque(maxlen=keep)
        self._history.append(self.snapshot())

    # ------------------------------------------------------------------ truth

    @property
    def person(self) -> Pose2D:
        return self.scenario.person(self.t)

    @property
    def others(self) -> tuple[Pose2D, ...]:
        return tuple(path(self.t) for path in self.scenario.others)

    @property
    def done(self) -> bool:
        return self.t >= self.scenario.duration

    def snapshot(self) -> Snapshot:
        return Snapshot(self.t, self.robot, self.person, self.others)

    def true_distance(self) -> float:
        """Real robot-to-person distance [m] (for metrics, not for the controller)."""
        p = self.person
        return math.hypot(p.x - self.robot.x, p.y - self.robot.y)

    # ------------------------------------------------------------------ commands

    def set_command(self, cmd: VelocityCmd) -> None:
        """Queue a body velocity; it starts acting after cmd_delay_s."""
        self._pending.append((self.t + self.cfg.cmd_delay_s, cmd))

    def step(self) -> None:
        """Advance the world by one time step."""
        while self._pending and self._pending[0][0] <= self.t + 1e-9:
            self._target = self._pending.popleft()[1]

        if self.trick is not None and self.t >= self.trick[1]:
            self.trick = None
        target = (
            (0.0, 0.0, 0.0)
            if self.sitting or self.trick is not None
            else (self._target.vx, self._target.vy, self._target.vyaw)
        )
        alpha = self.dt / (self.cfg.robot_tau_s + self.dt)
        vx, vy, vyaw = (v + alpha * (g - v) for v, g in zip(self.vel, target, strict=True))
        self.vel = (vx, vy, vyaw)

        r = self.robot
        c, s = math.cos(r.yaw), math.sin(r.yaw)
        self.robot = Pose2D(
            r.x + (c * vx - s * vy) * self.dt,
            r.y + (s * vx + c * vy) * self.dt,
            wrap_angle(r.yaw + vyaw * self.dt),
        )
        self.t += self.dt
        self._history.append(self.snapshot())

    # ------------------------------------------------------------------ fake camera

    def visible(self, snap: Snapshot) -> bool:
        """Could the camera see the target in this snapshot (ignoring random dropouts)?"""
        if any(a <= snap.t < b for a, b in self.scenario.occlusions):
            return False
        lx, ly = snap.robot.to_local(snap.person.x, snap.person.y)
        dist = math.hypot(lx, ly)
        if dist > self.cfg.perception.max_range_m:
            return False
        bearing = math.atan2(ly, lx)
        if abs(bearing) > self.half_fov:
            return False
        for other in snap.others:  # another person standing in the line of sight?
            ox, oy = snap.robot.to_local(other.x, other.y)
            odist = math.hypot(ox, oy)
            if 0 < odist < dist:
                angular_size = math.atan2(PERSON_RADIUS_M, odist)
                if abs(wrap_angle(math.atan2(oy, ox) - bearing)) < angular_size:
                    return False
        return True

    def lidar_points(
        self,
        rays: int = 360,
        noise_m: float = 0.02,
        max_range: float = 8.0,
        body_radius: float = 0.2,
        z: float = 0.68,
    ) -> np.ndarray:
        """Fake 360 deg LiDAR at waist height: 2D hit points (robot frame) on everyone's body.

        Returned as N x 3 (z = waist height above the ground offset used by
        lidar_people.detect_people with ground_z = -0.32), so the real pipeline applies.
        """
        snap = self.snapshot()
        bodies = [snap.robot.to_local(p.x, p.y) for p in (snap.person, *snap.others)]
        pts = []
        for k in range(rays):
            a = 2 * math.pi * k / rays
            dx, dy = math.cos(a), math.sin(a)
            best = max_range
            for cx, cy in bodies:  # ray-circle intersection
                b = dx * cx + dy * cy
                disc = b * b - (cx * cx + cy * cy - body_radius**2)
                if disc >= 0 and b > 0:
                    d = b - math.sqrt(disc)
                    if 0.1 < d < best:
                        best = d
            if best < max_range:
                d = best + self.rng.gauss(0.0, noise_m)
                pts.append((d * dx, d * dy, z))
        return np.array(pts).reshape(-1, 3)

    def perceive(self) -> Person | None:
        """What the fake camera reports now: a delayed, noisy Person, or None."""
        cutoff = self.t - self.cfg.perception.delay_s + 1e-9
        snap = None
        for s in self._history:  # newest snapshot that is at least delay_s old
            if s.t <= cutoff:
                snap = s
        if snap is None or not self.visible(snap):
            return None
        p = self.cfg.perception
        if self.rng.random() < p.dropout_prob:
            return None
        lx, ly = snap.robot.to_local(snap.person.x, snap.person.y)
        heading = wrap_angle(snap.person.yaw - snap.robot.yaw)
        return Person(
            x=lx + self.rng.gauss(0.0, p.noise_pos_m),
            y=ly + self.rng.gauss(0.0, p.noise_pos_m),
            heading=wrap_angle(heading + self.rng.gauss(0.0, p.noise_heading_rad)),
            confidence=0.9,
            track_id=TARGET_TRACK_ID,
            t=snap.t,
        )
