"""Tests for control/safe_move.py, written before the code (test-driven).

Each test is one rule from the spec at the top of safe_move.py.
Run:  pytest tests/unit/test_safe_move.py -v
"""

import math
import random

import pytest

from companion.control.safe_move import SafeMove
from companion.interfaces import Person, VelocityCmd
from companion.io.robots import MockRobot


def person(x=1.5, y=0.0, t=0.0):
    return Person(x=x, y=y, heading=0.0, confidence=0.9, track_id=1, t=t)


def cmd(vx=0.0, vy=0.0, vyaw=0.0, t=0.0):
    return VelocityCmd(vx=vx, vy=vy, vyaw=vyaw, t=t)


@pytest.fixture
def robot(clock):
    return MockRobot(clock=clock)


@pytest.fixture
def safe(robot, limits, clock):
    """A SafeMove that already sees a person 1.5 m ahead at t=0."""
    s = SafeMove(robot, limits, clock=clock)
    s.update_target(person(t=clock()))
    return s


# ---------------------------------------------------------------- rule 1: clamp


def test_command_inside_limits_passes_unchanged(safe, robot):
    sent = safe.command(cmd(0.2, -0.1, 0.3, t=0.0))
    assert sent == cmd(0.2, -0.1, 0.3, t=0.0)
    assert robot.sent() == [sent]
    assert safe.last_stop_reason is None


def test_exactly_at_limit_is_allowed(safe):
    assert safe.command(cmd(0.4, 0.0, 0.6)) == cmd(0.4, 0.0, 0.6)


def test_total_speed_is_capped_keeping_direction(safe):
    sent = safe.command(cmd(0.4, 0.3, 0.0))  # each axis OK, but together 0.5 m/s
    assert (sent.vx**2 + sent.vy**2) ** 0.5 == pytest.approx(0.4)
    assert sent.vy / sent.vx == pytest.approx(0.3 / 0.4)  # same direction
    sent = safe.command(cmd(9.0, -9.0, 0.0))
    assert (sent.vx**2 + sent.vy**2) ** 0.5 == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ((2.0, 0.0, 0.0), (0.4, 0.0, 0.0)),  # too fast forward
        ((-2.0, 0.0, 0.0), (-0.4, 0.0, 0.0)),  # too fast backward
        ((0.0, 1.0, 0.0), (0.0, 0.3, 0.0)),  # too fast left
        ((0.0, -1.0, 0.0), (0.0, -0.3, 0.0)),  # too fast right
        ((0.0, 0.0, 5.0), (0.0, 0.0, 0.6)),  # turning left too fast
        ((0.0, 0.0, -5.0), (0.0, 0.0, -0.6)),  # turning right too fast
        ((9.0, 0.0, 9.0), (0.4, 0.0, 0.6)),  # forward + turn, each on its own
    ],
)
def test_each_axis_is_clamped(safe, raw, expected):
    sent = safe.command(cmd(*raw, t=0.0))
    assert (sent.vx, sent.vy, sent.vyaw) == pytest.approx(expected)


def test_clamp_keeps_timestamp(safe, clock):
    clock.set(0.3)
    assert safe.command(cmd(5.0, t=0.25)).t == 0.25


def test_burst_of_random_commands_never_exceeds_limits(safe, robot, limits):
    rng = random.Random(42)
    for _ in range(1000):
        safe.command(cmd(rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-10, 10)))
    assert len(robot.sent()) == 1000
    for c in robot.sent():
        assert abs(c.vx) <= limits.vx_max
        assert abs(c.vy) <= limits.vy_max
        assert abs(c.vyaw) <= limits.vyaw_max
        assert (c.vx**2 + c.vy**2) ** 0.5 <= limits.v_total_max + 1e-9


# ---------------------------------------------------------------- rule 2: invalid


@pytest.mark.parametrize(
    "bad",
    [
        cmd(vx=math.nan),
        cmd(vy=math.nan),
        cmd(vyaw=math.nan),
        cmd(vx=math.inf),
        cmd(vyaw=-math.inf),
    ],
)
def test_nan_or_inf_is_blocked(safe, robot, bad):
    assert safe.command(bad) is None
    assert robot.sent() == []
    assert robot.actions()[-1] == "stop"
    assert safe.last_stop_reason == "invalid"


# ---------------------------------------------------------------- rule 3: kill


def test_kill_stops_immediately(safe, robot):
    safe.kill()
    assert robot.actions()[-1] == "stop"
    assert safe.is_killed


def test_kill_latches_until_reset(safe, robot):
    safe.kill()
    for _ in range(5):
        assert safe.command(cmd(0.1)) is None
    assert robot.sent() == []
    assert safe.last_stop_reason == "killed"

    safe.reset()
    assert not safe.is_killed
    assert safe.command(cmd(0.1)) == cmd(0.1)


def test_killed_wins_over_invalid(safe):
    safe.kill()
    safe.command(cmd(vx=math.nan))
    assert safe.last_stop_reason == "killed"


# ---------------------------------------------------------------- rule 4: target lost


def test_no_target_ever_seen_is_blocked(robot, limits, clock):
    s = SafeMove(robot, limits, clock=clock)
    assert s.command(cmd(0.1)) is None
    assert s.last_stop_reason == "target_lost"


def test_target_just_inside_timeout_is_ok(safe, clock):
    clock.set(0.99)
    safe.tick()  # keep the watchdog out of this test
    assert safe.command(cmd(0.1, t=0.99)) is not None


def test_target_older_than_timeout_is_blocked(safe, robot, clock):
    clock.set(1.01)
    assert safe.command(cmd(0.1, t=1.01)) is None
    assert robot.sent() == []
    assert safe.last_stop_reason == "target_lost"


def test_none_update_does_not_refresh_target(safe, clock):
    clock.set(0.8)
    safe.update_target(None)  # perception ran but saw nobody
    clock.set(1.2)
    assert safe.command(cmd(0.1)) is None
    assert safe.last_stop_reason == "target_lost"


def test_target_lost_uses_measurement_time_not_arrival_time(safe, clock):
    clock.set(2.0)
    safe.update_target(person(t=0.5))  # arrived late: measured 1.5 s ago
    assert safe.command(cmd(0.1)) is None
    assert safe.last_stop_reason == "target_lost"


def test_target_found_again_allows_motion(safe, clock):
    clock.set(1.5)
    assert safe.command(cmd(0.1)) is None
    safe.update_target(person(t=1.5))
    assert safe.command(cmd(0.1)) is not None


# ---------------------------------------------------------------- rule 5: too close


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (0.4, 0.0),  # straight ahead
        (0.0, -0.45),  # right beside
        (0.3, 0.3),  # diagonal: sqrt(0.18) = 0.42 m
    ],
)
def test_person_too_close_is_blocked(safe, robot, x, y):
    safe.update_target(person(x=x, y=y, t=0.0))
    assert safe.command(cmd(0.1)) is None
    assert robot.sent() == []
    assert safe.last_stop_reason == "too_close"


def test_person_just_outside_min_distance_is_ok(safe):
    safe.update_target(person(x=0.0, y=0.51, t=0.0))
    assert safe.command(cmd(0.1)) is not None


def test_target_lost_wins_over_too_close(safe, clock):
    safe.update_target(person(x=0.2, t=0.0))
    clock.set(1.5)
    safe.command(cmd(0.1))
    assert safe.last_stop_reason == "target_lost"


# ---------------------------------------------------------------- rule 6: watchdog


def _stops(robot):
    return robot.actions().count("stop")


def test_watchdog_quiet_before_timeout(safe, robot, clock):
    safe.command(cmd(0.2))
    clock.set(0.49)
    safe.tick()
    assert _stops(robot) == 0


def test_watchdog_fires_once_after_timeout(safe, robot, clock):
    safe.command(cmd(0.2))
    clock.set(0.51)
    safe.tick()
    assert _stops(robot) == 1
    assert safe.last_stop_reason == "watchdog"
    clock.set(0.7)
    safe.tick()
    safe.tick()
    assert _stops(robot) == 1  # does not spam stop()


def test_watchdog_rearms_after_new_command(safe, robot, clock):
    safe.command(cmd(0.2))
    clock.set(0.6)
    safe.tick()  # fires (1)
    safe.update_target(person(t=0.6))
    safe.command(cmd(0.2))  # accepted at 0.6
    clock.set(0.9)
    safe.tick()
    assert _stops(robot) == 1  # 0.3 s old: still fine
    clock.set(1.2)
    safe.tick()
    assert _stops(robot) == 2  # 0.6 s old: fires again


def test_blocked_commands_do_not_feed_the_watchdog(safe, robot, clock):
    safe.command(cmd(0.2))  # accepted at 0
    clock.set(0.3)
    safe.command(cmd(math.nan))  # blocked -> stop (1); must not count as "accepted"
    clock.set(0.6)
    safe.tick()
    assert _stops(robot) == 2  # watchdog still fires for the command at t=0


# ---------------------------------------------------------------- search turn (rule 4 exception)


def test_search_turn_allowed_after_target_lost(safe, robot, clock):
    clock.set(2.0)  # person last seen at 0 -> lost
    sent = safe.command(cmd(vyaw=0.25))
    assert sent == cmd(vyaw=0.25)
    assert safe.searching


def test_search_turn_is_capped(safe, clock):
    clock.set(2.0)
    assert safe.command(cmd(vyaw=-0.6)).vyaw == pytest.approx(-0.3)  # search cap, not 0.6


def test_search_turn_never_allows_walking(safe, robot, clock):
    clock.set(2.0)
    assert safe.command(cmd(vx=0.1, vyaw=0.2)) is None
    assert safe.last_stop_reason == "target_lost"
    assert not safe.searching


def test_search_turn_ends_after_search_max(safe, clock):
    clock.set(8.5)  # last seen at 0, search_max_s = 8
    assert safe.command(cmd(vyaw=0.2)) is None


def test_no_search_if_nobody_was_ever_seen(robot, limits, clock):
    s = SafeMove(robot, limits, clock=clock)
    assert s.command(cmd(vyaw=0.2)) is None


def test_kill_also_blocks_search(safe, clock):
    clock.set(2.0)
    safe.kill()
    assert safe.command(cmd(vyaw=0.2)) is None
    assert safe.last_stop_reason == "killed"


# ---------- backing away from a too-close person (rule 5 exception)


def test_backing_away_from_close_person_is_allowed_slowly(safe):
    safe.update_target(person(x=0.4, y=0.0, t=0.0))  # too close, straight ahead
    sent = safe.command(cmd(vx=-0.4, vyaw=0.5))
    assert sent is not None and safe.backing_off
    assert sent.vx == pytest.approx(-0.2)  # back_off_max
    assert sent.vyaw == pytest.approx(0.3)  # slow turning only


def test_moving_towards_or_sideways_near_person_still_blocked(safe):
    safe.update_target(person(x=0.4, y=0.0, t=0.0))
    assert safe.command(cmd(vx=0.1)) is None
    assert safe.command(cmd(vy=0.2)) is None  # sideways is not "away"
    assert safe.command(cmd(vyaw=0.3)) is None  # turning alone is not backing away
    assert safe.last_stop_reason == "too_close"
