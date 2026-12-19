"""The contract between modules. Change only with the owner's approval (CLAUDE.md §4).

Every module sends and receives only these types. That is why perception, gestures,
behaviour and control can each be tested alone and then swapped between mock, sim2d
and the real Go2 without changes.

Conventions for every type:
    * Units: metres, seconds, radians.
    * Robot frame: x forward, y left, yaw counter-clockwise (positive = turn left).
    * ``t`` is a timestamp in seconds from ``time.monotonic()`` (or the sim clock),
      taken when the data was *measured*, not when it was processed. This lets us
      compute end-to-end latency.

All messages are frozen (immutable), so they are safe to pass between threads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class Frame:
    """One camera image.

    Attributes:
        image: H x W x 3 uint8 array, BGR order (OpenCV default).
        t: capture time [s].
    """

    image: np.ndarray
    t: float


@dataclass(frozen=True)
class Person:
    """A tracked person, expressed in the robot frame.

    Attributes:
        x: distance ahead of the robot [m] (x forward).
        y: distance to the robot's left [m] (negative = right).
        heading: direction the person faces, in the robot frame [rad].
            0 = facing the same way as the robot, pi = facing the robot.
        confidence: detection confidence, 0..1.
        track_id: tracker ID; stays the same while the person is tracked.
        t: measurement time [s].
    """

    x: float
    y: float
    heading: float
    confidence: float
    track_id: int
    t: float


@dataclass(frozen=True)
class Command:
    """A discrete command from a gesture, the keyboard or a behaviour event.

    Attributes:
        name: command name, e.g. "stop", "follow", "sit", "stand", "lock_target".
            The gesture -> name mapping lives in configs/default.yaml.
        t: time the command fired [s].
    """

    name: str
    t: float


@dataclass(frozen=True)
class VelocityCmd:
    """A body velocity request for the robot, in the robot frame.

    Always passes through control/safe_move.py before reaching any robot.

    Attributes:
        vx: forward speed [m/s].
        vy: left speed [m/s] (negative = right).
        vyaw: turn rate [rad/s] (positive = counter-clockwise / left).
        t: time the command was created [s].
    """

    vx: float
    vy: float
    vyaw: float
    t: float
