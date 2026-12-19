"""Follow controller: turns "where the person is" into "how should the robot move".

Written by Claude at the owner's request (2026-12-08); explained in docs/control.md.
Output always goes through SafeMove before any robot.

Every call, in the robot frame (x forward, y left):
  1. Target point  = the person's position + the mode's offset, rotated by the
                     person's (smoothed) facing direction.
  2. vx, vy        = kp_lin * (vector from robot to target point)
                     + ki_lin * (that vector summed over time, capped at i_max),
                     with a deadband. The summed part removes the steady lag while
                     the person keeps walking (a PI controller).
  3. Approach limit: the part of the motion *towards the person* is limited, so the
                     robot never walks into them. Inside approach_stop_m it "holds"
                     (stands still, pet-friendly) or steps straight back at most
                     back_off_speed: always (back_off), or only when the LiDAR shows
                     free space behind it (back_off_if_clear, the default).
  4. vyaw          = kp_yaw * heading error. "Face" modes turn to face the person;
                     side modes stay parallel to the person but keep them in view.
  5. Rate limit    = speeds grow at most accel * dt per call (smooth starts). Slowing
                     down is immediate (safety), except the deadband's "close enough"
                     pause, which is smoothed so it doesn't cause stop-and-go lag.
If the person is missing or older than stale_s, the robot stops walking and turns on
the spot towards where it last saw them (search turn, at most search_max_s). SafeMove
lets only this pure turn through once the target counts as lost.
"""

from __future__ import annotations

import logging
import math

from companion.config import ModeOffset, ModesConfig
from companion.interfaces import Person, VelocityCmd

log = logging.getLogger(__name__)

FACE_MODES = {"track", "behind", "diagonal", "diagonal_left"}  # turn to face the person
SIDE_MODES = {"side_left", "side_right"}  # stay parallel, keep the person in view


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def target_point(px: float, py: float, heading: float, offset: ModeOffset) -> tuple[float, float]:
    """Where the robot should stand, in the robot frame.

    Args:
        px, py: person position in the robot frame [m].
        heading: direction the person faces, in the robot frame [rad].
        offset: (dx forward, dy left) in the *person's* frame [m].
    """
    c, s = math.cos(heading), math.sin(heading)
    return px + c * offset.dx - s * offset.dy, py + s * offset.dx + c * offset.dy


def yaw_goal(mode: str, bearing: float, heading: float, keep_in_view: float) -> float:
    """Desired robot heading change [rad], relative to where the robot faces now.

    Face modes: point the nose at the person (bearing).
    Side modes: point the nose the way the person faces, but never let the person get
    more than keep_in_view away from the nose (the camera only sees about +-60 deg).
    """
    if mode in SIDE_MODES:
        return bearing + _clip(_wrap(heading - bearing), -keep_in_view, keep_in_view)
    return bearing


class FollowController:
    """Callable controller: `cmd = controller(person, t)`. One instance per run."""

    def __init__(self, modes: ModesConfig, mode: str | None = None) -> None:
        self.p = modes.controller
        self.offsets = modes.modes
        self.mode = mode or modes.default_mode
        self.set_mode(self.mode)
        self.reset()

    def set_mode(self, mode: str) -> None:
        """Switch follow mode (track, behind, diagonal, side_left, side_right)."""
        if mode not in self.offsets:
            raise ValueError(f"unknown mode {mode!r}; choose from {sorted(self.offsets)}")
        if mode != getattr(self, "mode", None):
            log.info("mode -> %s", mode)
            self._integ = (0.0, 0.0)  # the old mode's lag says nothing about the new one
        self.mode = mode

    def reset(self) -> None:
        """Forget all memory (last command, smoothed heading)."""
        self._last = VelocityCmd(0.0, 0.0, 0.0, 0.0)
        self._last_t: float | None = None
        self._heading: tuple[float, float] | None = None  # smoothed (cos, sin)
        self._person_t: float | None = None
        self._integ = (0.0, 0.0)  # summed position error [m*s], robot frame
        self._last_seen: tuple[float, float] | None = None  # (bearing [rad], person.t [s])
        self._search_dir = 0.0  # +1 / -1 while searching, chosen once when the person is lost
        self._pos: tuple[float, float] | None = None  # smoothed person position, robot frame
        self._pos_t: float | None = None

    # ------------------------------------------------------------------ main call

    def __call__(self, person: Person | None, t: float) -> VelocityCmd:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        vx, vy, vyaw = self._desired(person, t, dt)
        cmd = self._rate_limit(vx, vy, vyaw, t, dt)
        self._last = cmd
        return cmd

    # ------------------------------------------------------------------ steps

    def _desired(self, person: Person | None, t: float, dt: float) -> tuple[float, float, float]:
        p = self.p
        self._in_deadband = False  # "close enough" pause: smoothed, not a hard stop
        self._integ = self._rotate(self._integ, -self._last.vyaw * dt)  # follow robot's turn
        if self._last_seen is not None:  # keep "where I last saw them" in the robot frame
            b, seen_t = self._last_seen
            self._last_seen = (_wrap(b - self._last.vyaw * dt), seen_t)
        if person is None or t - person.t > p.stale_s:
            self._heading = None
            self._pos = None
            self._integ = (0.0, 0.0)
            return 0.0, 0.0, self._search_turn(t)

        heading = self._smooth_heading(person, dt)
        offset = self.offsets[self.mode]
        px, py = self._smooth_position(person, dt)
        bearing = math.atan2(py, px)
        dist = math.hypot(px, py)
        self._last_seen = (bearing, person.t)  # fresh sighting: remember where
        self._search_dir = 0.0

        # turning
        e_yaw = _wrap(yaw_goal(self.mode, bearing, heading, math.radians(p.keep_in_view_deg)))
        vyaw = 0.0 if abs(e_yaw) < p.deadband_yaw_rad else p.kp_yaw * e_yaw
        if not offset.translate:
            return 0.0, 0.0, vyaw

        # walking towards the target point
        if self._keep_distance_only(offset, heading, bearing) and dist > 1e-6:
            # behind mode, or the person faces the robot: just keep the distance on the
            # line between us (no guessing which way they face; that guess flips easily)
            keep = math.hypot(offset.dx, offset.dy)
            tx, ty = px - px / dist * keep, py - py / dist * keep
        else:
            tx, ty = target_point(px, py, heading, offset)
        if math.hypot(tx, ty) < p.deadband_m:
            vx = vy = 0.0
            self._in_deadband = True
        else:
            ix, iy = self._integ[0] + tx * dt, self._integ[1] + ty * dt
            push = p.ki_lin * math.hypot(ix, iy)
            if push > p.i_max:  # anti-windup: don't let the memory grow without limit
                ix, iy = ix * p.i_max / push, iy * p.i_max / push
            self._integ = (ix, iy)
            vx = p.kp_lin * tx + p.ki_lin * ix
            vy = p.kp_lin * ty + p.ki_lin * iy

        # approach limit: never move towards the person faster than allowed. Safety uses the
        # RAW (newest) position, not the smoothed one, which can lag behind a person who
        # stepped closer.
        dist = min(dist, math.hypot(person.x, person.y))
        if dist > 1e-6:
            ux, uy = person.x / math.hypot(person.x, person.y), person.y / math.hypot(person.x, person.y)
            if dist < p.approach_stop_m:  # person is close: hold or step back, never closer
                if self._may_back_off(bearing):
                    speed = min(p.back_off_speed, p.approach_gain * (p.approach_stop_m - dist))
                    return -speed * ux, -speed * uy, vyaw  # straight away from them
                return 0.0, 0.0, vyaw  # hold: stand still, keep facing them
            allowed = p.approach_gain * (dist - p.approach_stop_m)
            towards = vx * ux + vy * uy
            if towards > allowed:
                vx += (allowed - towards) * ux
                vy += (allowed - towards) * uy
        return vx, vy, vyaw

    def set_rear_clearance(self, metres: float | None) -> None:
        """Free space behind the robot from the LiDAR [m]; None = unknown (no LiDAR)."""
        self._rear_clearance = metres

    def _may_back_off(self, bearing: float) -> bool:
        """on_approach rules: hold, back_off, or back_off_if_clear (LiDAR says it's free
        behind, and the person is in front so "away" really means backwards)."""
        p = self.p
        if p.on_approach == "back_off":
            return True
        if p.on_approach == "back_off_if_clear":
            clear = getattr(self, "_rear_clearance", None)
            return clear is not None and clear >= p.rear_clearance_m and abs(bearing) < 0.8
        return False

    def _search_turn(self, t: float) -> float:
        """Turn on the spot towards where the person was last seen, for a limited time."""
        p = self.p
        if self._last_seen is None or p.search_vyaw == 0.0:
            return 0.0
        bearing, seen_t = self._last_seen
        if t - seen_t > p.search_max_s:
            return 0.0
        if self._search_dir == 0.0:  # pick the side once, then keep sweeping that way
            self._search_dir = 1.0 if bearing >= 0.0 else -1.0
        return self._search_dir * p.search_vyaw

    @staticmethod
    def _rotate(v: tuple[float, float], angle: float) -> tuple[float, float]:
        c, s = math.cos(angle), math.sin(angle)
        return c * v[0] - s * v[1], s * v[0] + c * v[1]

    def _keep_distance_only(self, offset, heading: float, bearing: float) -> bool:
        """True: aim for 'distance d on the line to the person' instead of an offset spot."""
        if self.mode == "behind" and not self.p.behind_uses_heading:
            return True
        if offset.dx >= 0 or self.p.face_to_face_deg <= 0:
            return False
        towards_robot = _wrap(bearing + math.pi)  # direction from the person to the robot
        return abs(_wrap(heading - towards_robot)) < math.radians(self.p.face_to_face_deg)

    def _smooth_position(self, person: Person, dt: float) -> tuple[float, float]:
        """Low-pass filter the person's position (camera distance/side estimates jitter).

        The stored estimate is in the robot frame, so it is first moved by the robot's own
        motion since the last call (walk + turn); then the new measurement is blended in.
        """
        tau = self.p.position_filter_tau_s
        new = (person.x, person.y)
        if tau <= 0:
            return new
        if self._pos is not None and dt > 0:
            x, y = self._pos[0] - self._last.vx * dt, self._pos[1] - self._last.vy * dt
            self._pos = self._rotate((x, y), -self._last.vyaw * dt)
        if self._pos is None or math.hypot(new[0] - self._pos[0], new[1] - self._pos[1]) > 1.5:
            self._pos = new  # first sighting, or a jump too big to be the same estimate
        elif person.t != self._pos_t:
            age = 0.0 if self._pos_t is None else person.t - self._pos_t
            a = age / (tau + age) if age > 0 else 1.0
            self._pos = (self._pos[0] + a * (new[0] - self._pos[0]),
                         self._pos[1] + a * (new[1] - self._pos[1]))  # fmt: skip
        self._pos_t = person.t
        return self._pos

    def _smooth_heading(self, person: Person, dt: float) -> float:
        """Low-pass filter the person's facing direction (camera estimates are noisy).

        The stored estimate is in the robot frame, so it is first rotated by the robot's
        own turn since the last call; only then is the new measurement blended in.
        """
        if self._heading is not None and dt > 0:
            self._heading = self._rotate(self._heading, -self._last.vyaw * dt)
        new = (math.cos(person.heading), math.sin(person.heading))
        if self._heading is None:
            self._heading = new
        elif person.t != self._person_t:
            age = 0.0 if self._person_t is None else person.t - self._person_t
            a = age / (self.p.heading_filter_tau_s + age) if age > 0 else 1.0
            c, s = self._heading
            self._heading = (c + a * (new[0] - c), s + a * (new[1] - s))
        self._person_t = person.t
        return math.atan2(self._heading[1], self._heading[0])

    def _rate_limit(self, vx: float, vy: float, vyaw: float, t: float, dt: float) -> VelocityCmd:
        """Speeds grow by at most accel * dt per call; slowing down is immediate (safety).

        Exception: the deadband's "close enough, pause" is smoothed like a speed-up,
        otherwise every tiny pause became a hard stop and a slow restart (lag).
        """
        last = self._last
        smooth = self._in_deadband
        return VelocityCmd(
            vx=self._ramp(vx, last.vx, self.p.accel_lin * dt, smooth),
            vy=self._ramp(vy, last.vy, self.p.accel_lin * dt, smooth),
            vyaw=self._ramp(vyaw, last.vyaw, self.p.accel_yaw * dt, False),
            t=t,
        )

    @staticmethod
    def _ramp(new: float, old: float, step: float, smooth_down: bool = False) -> float:
        """Limit how fast a speed grows. Slowing down is immediate unless smooth_down."""
        if not smooth_down and new * old >= 0 and abs(new) <= abs(old):
            return new  # same direction, slower: brake at once
        if new * old < 0:  # direction change: brake to zero at once, then ramp the other way
            old = 0.0
        return _clip(new, old - step, old + step)
