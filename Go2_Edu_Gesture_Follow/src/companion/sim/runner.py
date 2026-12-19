"""Runs one scenario: fake camera -> controller -> SafeMove -> Sim2DRobot, at fixed rates.

The same loop is used live (with the view) and headless (in tests). Every velocity
command goes through SafeMove, exactly as it will on the real robot.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from companion.config import AppConfig
from companion.control.safe_move import SafeMove
from companion.interfaces import Person, VelocityCmd
from companion.io.robots import Sim2DRobot
from companion.sim.geometry import Pose2D
from companion.sim.scenarios import Scenario
from companion.sim.world2d import World2D

# A controller gets the latest perception result (may be None or old) and the time,
# and returns a velocity command, or None to send nothing this cycle.
Controller = Callable[[Person | None, float], VelocityCmd | None]


def still_controller(person: Person | None, t: float) -> VelocityCmd:
    """Always asks to stand still. Useful as a baseline."""
    return VelocityCmd(0.0, 0.0, 0.0, t)


@dataclass(frozen=True)
class StepLog:
    """One control cycle, for metrics and plots."""

    t: float
    robot: Pose2D
    person: Pose2D
    seen: bool
    requested: VelocityCmd | None
    sent: VelocityCmd | None
    stop_reason: str | None
    distance: float
    mode: str | None = None


@dataclass
class RunSummary:
    """Short numbers about a finished run."""

    scenario: str
    duration_s: float
    min_distance_m: float
    final_distance_m: float
    seen_fraction: float
    stops: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        stops = ", ".join(f"{k}={v}" for k, v in sorted(self.stops.items())) or "none"
        return (
            f"{self.scenario}: {self.duration_s:.1f} s | min distance {self.min_distance_m:.2f} m"
            f" | final distance {self.final_distance_m:.2f} m"
            f" | target seen {100 * self.seen_fraction:.0f} % | stops: {stops}"
        )


GROUND_Z = -0.32  # ground height in the robot frame [m] (lidar_people's ground_z)


class SimRunner:
    """One scenario run. Call step() repeatedly, or run() to the end."""

    def __init__(
        self,
        scenario: Scenario,
        cfg: AppConfig,
        controller: Controller,
        seed: int = 0,
        world: World2D | None = None,
        lidar: bool | str | None = False,
    ) -> None:
        """world: an already built world (e.g. World3D); default is a new World2D.
        lidar: fuse a fake LiDAR with the camera (perception/fusion.py). False/None = off;
        True or "config" = the kind in default.yaml (lidar.kind); "2d" / "3d" = that kind."""
        self.cfg = cfg
        self.controller = controller
        self.world = world or World2D(
            scenario, cfg.default.sim, cfg.default.camera.hfov_go2_deg, seed
        )
        self.robot = Sim2DRobot(self.world)
        self.safe = SafeMove(self.robot, cfg.safety, clock=lambda: self.world.t)
        self._control_dt = 1.0 / cfg.default.rates.control_hz
        self._perception_dt = 1.0 / cfg.default.rates.perception_hz
        self._next_control = 0.0
        self._next_perception = 0.0
        self.latest_person: Person | None = None
        self.last_lidar = None  # latest fake LiDAR points (N x 3), for drawing
        self.fusion = None
        kind = cfg.default.lidar.kind if lidar in (True, "config") else lidar
        self.lidar_kind: str | None = kind if kind in ("2d", "3d") else None
        if self.lidar_kind:
            from companion.perception.fusion import TargetFusion

            self.fusion = TargetFusion(lost_s=cfg.safety.lost_target_stop_s)
        self.last_log: StepLog | None = None
        self.log: list[StepLog] = []

    @property
    def done(self) -> bool:
        return self.world.done

    def step(self) -> None:
        """Advance one sim time step, running perception/control when they are due."""
        w = self.world
        if w.t + 1e-9 >= self._next_perception:
            self._next_perception += self._perception_dt
            person = w.perceive()
            if self.fusion is not None:
                from companion.perception.lidar_people import detect_people, rear_clearance

                plane = self.lidar_kind == "2d"
                if plane:  # flat scan on top of the robot, at thigh/hip height
                    z = self.cfg.default.lidar.plane_height_m + GROUND_Z
                    self.last_lidar = w.lidar_points(body_radius=0.15, z=z)
                else:
                    self.last_lidar = w.lidar_points()
                people = detect_people(self.last_lidar, plane=plane)
                person = self.fusion.update(person, people, w.t, w.vel)
                if hasattr(self.controller, "set_rear_clearance"):
                    clearance = rear_clearance(self.last_lidar, plane=plane)
                    self.controller.set_rear_clearance(clearance)
            if person is not None:
                self.latest_person = person
            self.safe.update_target(person)

        if w.t + 1e-9 >= self._next_control:
            self._next_control += self._control_dt
            requested = self.controller(self.latest_person, w.t)
            sent = self.safe.command(requested) if requested is not None else None
            self.safe.tick()
            self.last_log = StepLog(
                t=w.t,
                robot=w.robot,
                person=w.person,
                seen=w.visible(w.snapshot()),
                requested=requested,
                sent=sent,
                stop_reason=self.safe.last_stop_reason,
                distance=w.true_distance(),
                mode=getattr(self.controller, "mode", None),
            )
            self.log.append(self.last_log)
        w.step()

    def run(self) -> RunSummary:
        """Run to the end of the scenario and return a summary."""
        while not self.done:
            self.step()
        return self.summary()

    def summary(self) -> RunSummary:
        dists = [s.distance for s in self.log] or [math.nan]
        stops = Counter(
            s.stop_reason for s in self.log if s.sent is None and s.stop_reason is not None
        )
        seen = sum(s.seen for s in self.log) / max(1, len(self.log))
        return RunSummary(
            scenario=self.world.scenario.name,
            duration_s=self.world.t,
            min_distance_m=min(dists),
            final_distance_m=dists[-1],
            seen_fraction=seen,
            stops=dict(stops),
        )
