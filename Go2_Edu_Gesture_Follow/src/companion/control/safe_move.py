"""The safety layer. Every VelocityCmd goes through SafeMove before it reaches a robot.

Written by Claude at the owner's request (2026-12-07) and reviewed with her. Any change
must keep `pytest tests/unit/test_safe_move.py` passing and be shown to the owner first.

Rules (the spec):
  1. Clamp: each of vx, vy, vyaw is clamped on its own to +-limit from safety.yaml; then
     the total walking speed sqrt(vx^2 + vy^2) is capped at v_total_max by scaling vx and
     vy together (direction kept). Added 2026-12-08 with the owner's OK.
  2. Invalid: if any of vx, vy, vyaw is NaN or infinite -> block (reason "invalid").
  3. Kill: kill() stops the robot and latches. Every command is blocked (reason "killed")
     until reset() is called.
  4. Target lost: if no person was ever seen, or the latest person's measurement time
     ``person.t`` is more than lost_target_stop_s before now -> block (reason "target_lost").
     Exception, the SEARCH TURN (added 2026-12-08 with the owner's OK): if a person WAS seen
     less than search_max_s ago and the command is a pure turn on the spot (vx = vy = 0),
     it may pass with |vyaw| capped at search_vyaw_max. `searching` is True while this happens.
  5. Too close: if the latest person is closer than min_distance_m (straight-line distance
     sqrt(x^2 + y^2)) -> block (reason "too_close").
     Exception, BACKING AWAY (added 2026-12-09 with the owner's OK): a command that moves
     mostly straight away from the person may pass, its walking speed capped at
     back_off_max and its turn rate at search_vyaw_max. `backing_off` is True meanwhile.
     (Whether the space behind is free is checked by the controller with the LiDAR.)
  6. Watchdog: tick() is called every control loop. If the last *accepted* command is older
     than watchdog_s, call robot.stop() ONCE (reason "watchdog"). It fires again only after
     a new command has been accepted and then expired again.

"Block" means: do NOT call robot.send(); call robot.stop(); set last_stop_reason; return None.
Check order when several rules apply: killed, invalid, target_lost, too_close.
When a command is accepted: send the clamped command (keep its ``t``), return it, and set
last_stop_reason to None.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

from companion.config import SafetyConfig
from companion.interfaces import Person, VelocityCmd
from companion.io.robots import Robot

log = logging.getLogger(__name__)


def _clamp(value: float, limit: float) -> float:
    """Keep value inside [-limit, +limit]."""
    return max(-limit, min(limit, value))


class SafeMove:
    """Sits between the controller and the robot and enforces configs/safety.yaml."""

    def __init__(
        self,
        robot: Robot,
        limits: SafetyConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.robot = robot
        self.limits = limits
        self._clock = clock
        self.last_stop_reason: str | None = None
        self._person: Person | None = None  # latest person seen (None = never seen)
        self._killed = False  # kill latch
        self._last_accepted_t: float | None = None  # clock time of the last sent command
        self._watchdog_fired = False  # so the watchdog stops only once per expiry
        self.searching = False  # True while a search turn is being let through
        self.backing_off = False  # True while backing away from a too-close person

    # ------------------------------------------------------------------ inputs

    def update_target(self, person: Person | None) -> None:
        """Give SafeMove the latest perception result.

        None means "no target this frame": it must NOT refresh the lost-target timer.
        """
        if person is not None:
            self._person = person

    def command(self, cmd: VelocityCmd) -> VelocityCmd | None:
        """Check, clamp and forward one command. Returns what was sent, or None if blocked."""
        reason = self._block_reason(cmd)
        lim = self.limits
        self.searching = reason == "target_lost" and self._search_allowed(cmd)
        self.backing_off = reason == "too_close" and self._moving_away(cmd)
        if reason is not None and not (self.searching or self.backing_off):
            return self._block(reason)
        if self.backing_off:
            speed = math.hypot(cmd.vx, cmd.vy)
            scale = min(1.0, lim.back_off_max / speed) if speed > 0 else 0.0
            safe = VelocityCmd(
                cmd.vx * scale, cmd.vy * scale, _clamp(cmd.vyaw, lim.search_vyaw_max), cmd.t
            )
            self.robot.send(safe)
            self._last_accepted_t = self._clock()
            self._watchdog_fired = False
            self.last_stop_reason = None
            return safe

        yaw_cap = lim.search_vyaw_max if self.searching else lim.vyaw_max
        vx, vy = _clamp(cmd.vx, lim.vx_max), _clamp(cmd.vy, lim.vy_max)
        speed = math.hypot(vx, vy)
        if speed > lim.v_total_max:  # keep the direction, shorten the step
            vx, vy = vx * lim.v_total_max / speed, vy * lim.v_total_max / speed
        safe = VelocityCmd(vx=vx, vy=vy, vyaw=_clamp(cmd.vyaw, yaw_cap), t=cmd.t)
        if safe != cmd:
            log.debug("clamped %s -> %s", cmd, safe)
        self.robot.send(safe)
        self._last_accepted_t = self._clock()
        self._watchdog_fired = False
        self.last_stop_reason = None
        return safe

    def tick(self) -> None:
        """Call once per control loop. Runs the watchdog (rule 6)."""
        if self._last_accepted_t is None or self._watchdog_fired:
            return
        if self._clock() - self._last_accepted_t > self.limits.watchdog_s:
            self._watchdog_fired = True
            self._block("watchdog")

    # ------------------------------------------------------------------ emergency

    def kill(self) -> None:
        """Emergency stop. Stops the robot now and blocks everything until reset()."""
        self._killed = True
        self._block("killed")
        log.warning("KILL: robot stopped, commands blocked until reset()")

    def reset(self) -> None:
        """Clear the kill latch. Does not clear the target: the other rules still apply."""
        self._killed = False
        log.warning("kill latch reset")

    @property
    def is_killed(self) -> bool:
        """True while the kill latch is on."""
        return self._killed

    # ------------------------------------------------------------------ internals

    def _block_reason(self, cmd: VelocityCmd) -> str | None:
        """Return why cmd must be blocked, or None if it may go (rules 2-5, in order)."""
        if self._killed:
            return "killed"
        if not all(math.isfinite(v) for v in (cmd.vx, cmd.vy, cmd.vyaw)):
            return "invalid"
        p = self._person
        if p is None or self._clock() - p.t > self.limits.lost_target_stop_s:
            return "target_lost"
        if math.hypot(p.x, p.y) < self.limits.min_distance_m:
            return "too_close"
        return None

    def _moving_away(self, cmd: VelocityCmd) -> bool:
        """Backing away: the walking direction points mostly away from the person."""
        p = self._person
        dist = math.hypot(p.x, p.y) if p is not None else 0.0
        speed = math.hypot(cmd.vx, cmd.vy)
        if p is None or dist < 1e-6 or speed < 1e-6:
            return False
        towards = (cmd.vx * p.x + cmd.vy * p.y) / dist
        return towards < -0.9 * speed  # within ~25 deg of straight away

    def _search_allowed(self, cmd: VelocityCmd) -> bool:
        """Search turn: a person was seen recently enough, and the command only turns."""
        p = self._person
        if p is None or self._clock() - p.t > self.limits.search_max_s:
            return False
        return cmd.vx == 0.0 and cmd.vy == 0.0 and cmd.vyaw != 0.0

    def _block(self, reason: str) -> None:
        """Stop the robot and remember why. Always returns None."""
        self.robot.stop()
        self.searching = False
        self.backing_off = False
        if reason != self.last_stop_reason:
            log.info("stop: %s", reason)
        self.last_stop_reason = reason
        return None
