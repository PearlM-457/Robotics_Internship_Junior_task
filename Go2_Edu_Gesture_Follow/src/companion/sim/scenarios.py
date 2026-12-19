"""Scripted walks for the 2D sim.

A person path is a function: time [s] -> Pose2D in the world frame. Paths are built from
simple segments (walk / turn / stop). All scenarios start with the robot at the origin
facing +x and the person 1.5 m ahead, walking away from the robot.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass

from companion.sim.geometry import Pose2D, wrap_angle

PersonPath = Callable[[float], Pose2D]


class SegmentPath:
    """A person path made of segments, followed one after another.

    Segments:
        ("walk", distance_m, speed_mps)   walk straight ahead
        ("turn", angle_rad, duration_s)   turn on the spot (positive = left)
        ("stop", duration_s)              stand still
    After the last segment the person stays where they ended.
    """

    def __init__(self, start: Pose2D, segments: list[tuple]) -> None:
        self._segs: list[tuple[float, float, str, Pose2D, float]] = []
        pose, t = start, 0.0
        for seg in segments:
            kind = seg[0]
            if kind == "walk":
                dist, speed = seg[1], seg[2]
                dur = dist / speed
                self._segs.append((t, dur, kind, pose, speed))
                pose = pose.moved(dist)
            elif kind == "turn":
                angle, dur = seg[1], seg[2]
                self._segs.append((t, dur, kind, pose, angle / dur))
                pose = Pose2D(pose.x, pose.y, wrap_angle(pose.yaw + angle))
            elif kind == "stop":
                dur = seg[1]
                self._segs.append((t, dur, kind, pose, 0.0))
            else:
                raise ValueError(f"unknown segment {seg!r}")
            t += dur
        self.duration = t
        self.end = pose

    def __call__(self, t: float) -> Pose2D:
        for t0, dur, kind, p, rate in self._segs:
            if t < t0 + dur:
                tau = max(0.0, t - t0)
                if kind == "walk":
                    return p.moved(rate * tau)
                if kind == "turn":
                    return Pose2D(p.x, p.y, wrap_angle(p.yaw + rate * tau))
                return p
        return self.end


@dataclass(frozen=True)
class Scenario:
    """One scripted test.

    Attributes:
        name: short name, used on the command line.
        duration: how long to run [s].
        person: the target person's path.
        others: paths of other people (they can hide the target from the camera).
        occlusions: time windows (start, end) [s] when the target is hidden, e.g. behind a wall.
        robot_start: robot pose at t = 0 (world frame).
    """

    name: str
    duration: float
    person: PersonPath
    others: tuple[PersonPath, ...] = ()
    occlusions: tuple[tuple[float, float], ...] = ()
    robot_start: Pose2D = Pose2D(0.0, 0.0, 0.0)


PERSON_START = Pose2D(1.5, 0.0, 0.0)
SETTLE_S = 3.0  # extra time after the walk so the robot can catch up


def _scenario(name: str, segments: list[tuple], **kwargs) -> Scenario:
    path = SegmentPath(PERSON_START, segments)
    return Scenario(name=name, duration=path.duration + SETTLE_S, person=path, **kwargs)


def straight(v: float) -> Scenario:
    """Walk 10 m straight."""
    return _scenario("straight", [("walk", 10.0, v)])


def turn90(v: float) -> Scenario:
    """Walk 4 m, turn left 90 degrees, walk 4 m."""
    return _scenario("turn90", [("walk", 4.0, v), ("turn", math.pi / 2, 1.0), ("walk", 4.0, v)])


def stop_and_go(v: float) -> Scenario:
    """Walk 3 m, stand 3 s, walk 3 m."""
    return _scenario("stop_and_go", [("walk", 3.0, v), ("stop", 3.0), ("walk", 3.0, v)])


def u_turn(v: float) -> Scenario:
    """Walk 4 m, turn around via a 1 m side step, walk back 4 m past the robot."""
    half = math.pi / 2
    return _scenario(
        "u_turn",
        [("walk", 4.0, v), ("turn", half, 1.0), ("walk", 1.0, v), ("turn", half, 1.0),
         ("walk", 4.0, v)],
    )  # fmt: skip


def crossing(v: float) -> Scenario:
    """Walk 8 m. Around t = 8 s a second person crosses between the robot and the target."""
    t_cross = 8.0
    x_cross = PERSON_START.x + v * t_cross - 0.6
    walker_speed = 0.8
    wait = t_cross - 3.0 / walker_speed
    other = SegmentPath(
        Pose2D(x_cross, -3.0, math.pi / 2), [("stop", wait), ("walk", 6.0, walker_speed)]
    )
    return _scenario("crossing", [("walk", 8.0, v)], others=(other,))


def occlusion(v: float) -> Scenario:
    """Walk 8 m; the target is hidden from the camera for 2 s (t = 8..10 s)."""
    return _scenario("occlusion", [("walk", 8.0, v)], occlusions=((8.0, 10.0),))


def too_fast(v: float) -> Scenario:
    """Walk 10 m at 1.2 m/s, faster than the robot's 0.4 m/s cap. The `v` argument is ignored."""
    return _scenario("too_fast", [("walk", 10.0, 1.2)])


SCENARIOS: dict[str, Callable[[float], Scenario]] = {
    "straight": straight,
    "turn90": turn90,
    "stop_and_go": stop_and_go,
    "u_turn": u_turn,
    "crossing": crossing,
    "occlusion": occlusion,
    "too_fast": too_fast,
}


def make_scenario(name: str, person_speed: float, robot_start: Pose2D | None = None) -> Scenario:
    """Build a scenario by name. Raises KeyError with the valid names if unknown.

    robot_start: optional start pose for the robot (default: origin, facing +x).
    """
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    scenario = SCENARIOS[name](person_speed)
    if robot_start is not None:
        scenario = dataclasses.replace(scenario, robot_start=robot_start)
    return scenario


def start_in_position(mode: str, dx: float, dy: float, keep_in_view_rad: float) -> Pose2D:
    """Robot start pose already at the mode's target point, as after "lock target".

    Face modes face the person; side modes are turned so the person is just in view.
    Track mode has no offset, so the robot keeps the default start.
    """
    if dx == 0 and dy == 0:
        return Scenario.__dataclass_fields__["robot_start"].default
    x, y = PERSON_START.to_world(dx, dy)
    bearing = math.atan2(PERSON_START.y - y, PERSON_START.x - x)
    if mode.startswith("side"):
        yaw = bearing + max(-keep_in_view_rad, min(keep_in_view_rad, -bearing))
    else:
        yaw = bearing
    return Pose2D(x, y, yaw)
