"""Robot backends. Every backend has the same four methods (the Robot protocol).

MockRobot and Sim2DRobot are here. Go2Robot is in io/go2.py (gate V2+, triple lock).
Code above this layer never knows which backend it is talking to.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from companion.interfaces import VelocityCmd

log = logging.getLogger(__name__)


class Robot(Protocol):
    """What every robot backend must provide."""

    def send(self, cmd: VelocityCmd) -> None:
        """Walk with this body velocity (robot frame) until the next command."""
        ...

    def stop(self) -> None:
        """Stop walking now and stay standing."""
        ...

    def stand(self) -> None:
        """Stand up."""
        ...

    def sit(self) -> None:
        """Sit down (like a dog)."""
        ...

    def trick(self, name: str) -> None:
        """A built-in trick: "heart" or "dance". Callers check that it's allowed."""
        ...


@dataclass(frozen=True)
class RobotEvent:
    """One call received by MockRobot.

    Attributes:
        t: clock time when the call arrived [s].
        action: "send", "stop", "stand" or "sit".
        cmd: the VelocityCmd for "send", otherwise None.
    """

    t: float
    action: str
    cmd: VelocityCmd | None = None


class MockRobot:
    """A fake robot: it moves nothing and only records every call with a timestamp.

    Used by unit tests and as the safe default backend (`--robot mock`).
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.events: list[RobotEvent] = []

    def _record(self, action: str, cmd: VelocityCmd | None = None) -> None:
        event = RobotEvent(t=self._clock(), action=action, cmd=cmd)
        self.events.append(event)
        log.debug("MockRobot %s %s", action, cmd or "")

    def send(self, cmd: VelocityCmd) -> None:
        self._record("send", cmd)

    def stop(self) -> None:
        self._record("stop")

    def stand(self) -> None:
        self._record("stand")

    def sit(self) -> None:
        self._record("sit")

    def trick(self, name: str) -> None:
        self._record(f"trick:{name}")

    # ---- helpers for tests
    def actions(self) -> list[str]:
        """All recorded action names, in order."""
        return [e.action for e in self.events]

    def sent(self) -> list[VelocityCmd]:
        """All VelocityCmds that reached the robot, in order."""
        return [e.cmd for e in self.events if e.action == "send" and e.cmd is not None]


class Sim2DRobot:
    """Robot backend on top of the 2D sim (`--robot sim2d`).

    Takes any object with `set_command(VelocityCmd)`, a `sitting` flag and a time `t`
    (World2D), so this module doesn't depend on the sim package.
    """

    def __init__(self, world) -> None:
        self.world = world

    def send(self, cmd: VelocityCmd) -> None:
        self.world.set_command(cmd)

    def stop(self) -> None:
        self.world.set_command(VelocityCmd(0.0, 0.0, 0.0, self.world.t))

    def stand(self) -> None:
        self.world.sitting = False

    def sit(self) -> None:
        self.world.set_command(VelocityCmd(0.0, 0.0, 0.0, self.world.t))
        self.world.sitting = True

    def trick(self, name: str, seconds: float = 3.0) -> None:
        """In the sim a trick just holds the robot still for a moment and shows on screen."""
        self.world.set_command(VelocityCmd(0.0, 0.0, 0.0, self.world.t))
        self.world.trick = (name, self.world.t + seconds)
