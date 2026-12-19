"""Behaviour manager: what the robot is doing, driven by Commands and perception events.

States (docs/state_machine.md has the diagram):
  IDLE      standing, no boss (target) locked
  LOCKING   looking for someone to lock (the person nearest the image centre)
  STOPPED   boss locked, standing still
  FOLLOW    following the boss in `mode`
  LOST      was following, boss unseen: search turn; back to FOLLOW when seen again,
            to STOPPED (still the boss's robot) after lost_timeout_s
  SITTING   sitting; only "stand" gets it up
  PAUSED    gesture lock (crossed arms): stands still, ignores every gesture except
            "stop" and "pause" (which unpauses into STOPPED)
  BACKING   two palms: walks straight back, slowly, for back_up_s at most, then STOPPED.
            Only with a boss; the controller cancels it if the LiDAR doesn't show free
            space behind (or there is no LiDAR). Any other command ends it.

Rules:
  * "stop" always wins and always works (also when PAUSED).
  * "follow_<mode>" (one finger, two fingers, arm out) sets the mode AND starts following;
    if nobody is locked yet, the person doing it becomes the boss.
  * Owner protection: losing the boss never hands control to someone else. Only
    "unlock" (keyboard U) or perception giving up after reid_window_s ends it.
  * Tricks ("heart", "dance") only when IDLE or STOPPED and the boss is at least
    tricks_min_distance_m away.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from companion.interfaces import Command

log = logging.getLogger(__name__)

MODES = ("track", "behind", "diagonal", "diagonal_left", "side_left", "side_right")
MODE_CYCLE = ("behind", "diagonal", "diagonal_left", "side_left", "side_right", "track")
FOLLOW_MODES = {"follow_behind": "behind", "follow_diagonal_right": "diagonal",
                "follow_diagonal_left": "diagonal_left", "follow_side_left": "side_left",
                "follow_side_right": "side_right", "follow_track": "track"}  # fmt: skip
TRICKS = ("heart", "dance", "hello")

# Keyboard fallback for every command (also the backup on robot day).
KEYBOARD = {
    " ": "stop", "f": "follow", "s": "sit", "t": "stand", "l": "lock_target", "u": "unlock",
    "x": "pause", "h": "heart", "d": "dance", "g": "hello", "p": "photo", "b": "back_up",
    "n": "next_mode",
    "1": "mode:track", "2": "mode:behind", "3": "mode:diagonal", "6": "mode:diagonal_left",
    "4": "mode:side_left", "5": "mode:side_right",
}  # fmt: skip


class State(str, Enum):  # noqa: UP042 (StrEnum is 3.11+; keep 3.10-compatible)
    IDLE = "IDLE"
    LOCKING = "LOCKING"
    STOPPED = "STOPPED"
    FOLLOW = "FOLLOW"
    LOST = "LOST"
    SITTING = "SITTING"
    PAUSED = "PAUSED"
    BACKING = "BACKING"


@dataclass(frozen=True)
class Output:
    """What the rest of the system should do now.

    follow: run the follow controller (FOLLOW or LOST); otherwise send zero speed.
    action: one-off action now: "stand", "sit", "heart", "dance", "hello", "photo", or None.
    request_lock / request_unlock: ask perception to (un)lock the boss.
    """

    state: State
    mode: str
    follow: bool
    action: str | None = None
    request_lock: bool = False
    request_unlock: bool = False


class Behaviour:
    """Feed it Commands and a per-frame perception update; read its Output."""

    def __init__(
        self,
        default_mode: str = "behind",
        lost_after_s: float = 1.0,
        lost_timeout_s: float = 8.0,
        tricks_min_distance_m: float = 1.5,
        back_up_s: float = 5.0,
    ) -> None:
        self.state = State.IDLE
        self.mode = default_mode
        self.lost_after_s = lost_after_s
        self.lost_timeout_s = lost_timeout_s
        self.tricks_min_distance_m = tricks_min_distance_m
        self.back_up_s = back_up_s  # = back_up_max_m / back_off_speed
        self._back_until = 0.0
        self.distance: float | None = None  # boss distance [m], from perception
        self._unseen_since: float | None = None
        self._lost_since = 0.0
        self._follow_when_locked = False  # "follow" given before anyone was locked
        self._locked = False  # perception has a boss (from the last perception() call)
        self.last_ignored: tuple[str, str, float] | None = None  # (command, why, t) for screens

    # ------------------------------------------------------------------ inputs

    def command(self, cmd: Command) -> Output:
        """Apply one Command (from gestures or keyboard)."""
        name, before = cmd.name, self.state
        action, lock, unlock = None, False, False
        why: str | None = None

        if self.state == State.PAUSED:
            if name == "pause":
                self.state = State.STOPPED  # unpause into a safe, still state
            elif name == "unlock":
                self.state, unlock = State.IDLE, True
            elif name != "stop":  # stop: already standing still
                why = "paused - cross your arms again to resume"
        elif self.state == State.SITTING:
            if name == "stand":
                self.state, action = State.STOPPED if self._locked else State.IDLE, "stand"
            elif name == "unlock":
                unlock = True
            elif name == "photo":  # the camera can take photos while sitting
                action = "photo"
            elif name != "stop":  # stop: already still
                why = "resting (lying down) - show thumb up to stand first"
        elif name == "stop":
            self.state = State.STOPPED if self.state != State.IDLE else State.IDLE
        elif name == "pause":
            self.state = State.PAUSED
        elif name == "sit":
            self.state, action = State.SITTING, "sit"
        elif name == "stand":
            action = "stand"
        elif name == "lock_target":
            self.state, lock = State.LOCKING, True
        elif name == "unlock":
            self.state, unlock = State.IDLE, True
        elif name == "follow" or name in FOLLOW_MODES:
            if name in FOLLOW_MODES:
                self.mode = FOLLOW_MODES[name]
            if self.state in (State.STOPPED, State.LOST, State.FOLLOW, State.BACKING):
                self.state = State.FOLLOW
            elif self.state in (State.IDLE, State.LOCKING):
                self.state, lock = State.LOCKING, True
                self._follow_when_locked = True
        elif name == "photo":  # countdown + burst; the robot doesn't move
            action = "photo"
        elif name == "back_up":
            if self.state in (State.STOPPED, State.FOLLOW, State.LOST, State.BACKING):
                self.state, self._back_until = State.BACKING, cmd.t + self.back_up_s
            else:
                why = "back up needs a boss: lock first (Forward or L)"
        elif name in TRICKS:
            far_enough = self.distance is None or self.distance >= self.tricks_min_distance_m
            if self.state in (State.IDLE, State.STOPPED) and far_enough:
                action = name
            elif self.state not in (State.IDLE, State.STOPPED):
                why = "tricks only when stopped - show open palm first"
            else:
                why = f"tricks only when you are >= {self.tricks_min_distance_m:.1f} m away"
        elif name == "next_mode":
            i = MODE_CYCLE.index(self.mode) if self.mode in MODE_CYCLE else -1
            self.mode = MODE_CYCLE[(i + 1) % len(MODE_CYCLE)]
        elif name in ("side_left", "side_right"):
            self.mode = name
        elif name.startswith("mode:") and name[5:] in MODES:
            self.mode = name[5:]
        else:
            log.debug("ignored command %s in %s", name, self.state)

        if why:
            self.last_ignored = (name, why, cmd.t)
            log.info("ignored %s: %s", name, why)
        if self.state != before:
            log.info("%s --%s--> %s", before.value, name, self.state.value)
        return self._out(action, lock, unlock)

    def perception(
        self, t: float, target_locked: bool, target_visible: bool, distance: float | None = None
    ) -> Output:
        """Call every frame with perception's view of the boss (distance in metres)."""
        self._locked = target_locked
        if distance is not None:
            self.distance = distance
        if target_visible:
            self._unseen_since = None
        elif self._unseen_since is None:
            self._unseen_since = t

        if self.state == State.LOCKING and target_locked:
            self.state = State.FOLLOW if self._follow_when_locked else State.STOPPED
            self._follow_when_locked = False
            log.info("LOCKING -> %s", self.state.value)
        elif self.state == State.FOLLOW and self._unseen_since is not None:
            if t - self._unseen_since >= self.lost_after_s:
                self.state, self._lost_since = State.LOST, t
                log.info("FOLLOW -> LOST")
        elif self.state == State.LOST:
            if target_visible:
                self.state = State.FOLLOW
                log.info("LOST -> FOLLOW (found again)")
            elif not target_locked:
                self.state = State.IDLE
                log.info("LOST -> IDLE (perception gave up on the boss)")
            elif t - self._lost_since >= self.lost_timeout_s:
                self.state = State.STOPPED  # owner protection: wait for the boss, keep the lock
                log.info("LOST -> STOPPED (waiting for the boss)")
        elif self.state == State.BACKING and t >= self._back_until:
            self.state = State.STOPPED
            log.info("BACKING -> STOPPED (backed up far enough)")
        elif (
            self.state in (State.STOPPED, State.FOLLOW, State.PAUSED, State.BACKING)
            and not target_locked
        ):
            self.state = State.IDLE
        return self._out(None, False, False)

    def cancel_backing(self, why: str, t: float) -> None:
        """The controller refuses to back up (no LiDAR / something behind): stop instead."""
        if self.state == State.BACKING:
            self.state = State.STOPPED
            self.last_ignored = ("back_up", why, t)
            log.info("BACKING -> STOPPED: %s", why)

    def key(self, char: str, t: float) -> Output | None:
        """Keyboard fallback: one character -> command, or None if not mapped."""
        name = KEYBOARD.get(char.lower())
        return self.command(Command(name, t)) if name else None

    # ------------------------------------------------------------------ output

    def _out(self, action: str | None, lock: bool, unlock: bool) -> Output:
        return Output(
            state=self.state,
            mode=self.mode,
            follow=self.state in (State.FOLLOW, State.LOST),
            action=action,
            request_lock=lock,
            request_unlock=unlock,
        )

    @property
    def output(self) -> Output:
        return self._out(None, False, False)
