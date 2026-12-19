"""Gesture names -> Commands, with hold-time debounce.

A raw gesture flickers from frame to frame. A Command fires only when the same gesture
has been held for hold_s (stop: stop_hold_s), and the same Command can't fire again
within repeat_block_s ("stop" is never blocked: it must always work). Showing another
gesture restarts the hold; a short dropout (the camera missing the hand for up to
GAP_S) does not, so one lost frame no longer resets a gesture you are still holding.
"""

from __future__ import annotations

import logging

from companion.config import GesturesConfig
from companion.interfaces import Command

log = logging.getLogger(__name__)
GAP_S = 0.3  # a gesture missing for at most this long still counts as held [s]
MAX_GAP_S = 1.6  # on a slow computer the allowed gap grows with the frame interval, up to this


class GestureDebouncer:
    """Feed one raw gesture per frame; get a Command when it has been held long enough."""

    def __init__(self, cfg: GesturesConfig) -> None:
        self.cfg = cfg
        self.names = dict(cfg.mapping)  # raw gesture name -> command name
        self._candidate: str | None = None  # raw gesture being held
        self._since = 0.0
        self._fired = False
        self._last_fire: dict[str, float] = {}
        self._last_seen = 0.0  # when the held gesture was last actually seen
        self._prev_t: float | None = None
        self._dt = 0.0  # typical time between frames (smoothed) [s]

    def gap_allowed(self) -> float:
        """How long a held gesture may go unseen: GAP_S, or 1.5 frames on a slow computer."""
        return min(MAX_GAP_S, max(GAP_S, 1.5 * self._dt))

    def command_for(self, gesture: str | None) -> str | None:
        return self.names.get(gesture) if gesture else None

    def hold_needed(self, command: str | None) -> float:
        if command == "stop":
            return self.cfg.stop_hold_s
        return self.cfg.pause_hold_s if command == "pause" else self.cfg.hold_s

    def progress(self, t: float) -> float:
        """How far the current hold is, 0..1 (for the on-screen bar)."""
        cmd = self.command_for(self._candidate)
        if cmd is None or self._fired:
            return 0.0
        return min(1.0, (t - self._since) / self.hold_needed(cmd))

    def update(self, gesture: str | None, score: float, t: float) -> Command | None:
        """One frame. gesture: raw name (e.g. "Open_Palm") or None; score 0..1; t [s]."""
        if self._prev_t is not None and t > self._prev_t:
            dt = t - self._prev_t
            self._dt = dt if self._dt == 0.0 else 0.8 * self._dt + 0.2 * dt
        self._prev_t = t
        gap = self.gap_allowed()
        if gesture is not None and (score < self.cfg.min_score or gesture not in self.names):
            gesture = None
        if gesture is None and self._candidate is not None and t - self._last_seen <= gap:
            return None  # a short dropout: keep holding, but don't fire on a missing frame
        gap_too_long = gesture is not None and t - self._last_seen > gap
        if gesture != self._candidate or gap_too_long:  # new gesture, or shown again
            self._candidate, self._since, self._fired = gesture, t, False
            self._last_seen = t
            return None
        self._last_seen = t
        cmd = self.command_for(gesture)
        if cmd is None or self._fired or t - self._since < self.hold_needed(cmd):
            return None
        last = self._last_fire.get(cmd)
        if cmd != "stop" and last is not None and t - last < self.cfg.repeat_block_s:
            return None
        self._fired = True
        self._last_fire[cmd] = t
        log.info("gesture %s -> %s", gesture, cmd)
        return Command(cmd, t)
