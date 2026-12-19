"""Every behaviour transition, including "stop always wins"."""

import pytest

from companion.behaviour.state_machine import Behaviour, State
from companion.interfaces import Command


def c(name, t=0.0):
    return Command(name, t)


@pytest.fixture
def b():
    return Behaviour(default_mode="behind", lost_after_s=1.0, lost_timeout_s=8.0)


def follow_ready(b):
    b.command(c("lock_target"))
    b.perception(0.0, target_locked=True, target_visible=True)
    b.command(c("follow"))
    assert b.state == State.FOLLOW


def test_lock_then_follow(b):
    out = b.command(c("lock_target"))
    assert out.state == State.LOCKING and out.request_lock
    assert b.perception(0.1, True, True).state == State.STOPPED
    out = b.command(c("follow"))
    assert out.state == State.FOLLOW and out.follow and out.mode == "behind"


def test_follow_without_target_locks_first(b):
    out = b.command(c("follow"))
    assert out.state == State.LOCKING and out.request_lock
    assert b.perception(0.1, True, True).state == State.FOLLOW


@pytest.mark.parametrize("setup", ["LOCKING", "STOPPED", "FOLLOW", "LOST"])
def test_stop_always_wins(b, setup):
    if setup == "LOCKING":
        b.command(c("lock_target"))
    elif setup == "STOPPED":
        b.command(c("lock_target"))
        b.perception(0, True, True)
    else:
        follow_ready(b)
        if setup == "LOST":
            b.perception(0.5, True, False)
            b.perception(1.6, True, False)
            assert b.state == State.LOST
    out = b.command(c("stop"))
    assert out.state == State.STOPPED and not out.follow


def test_lost_and_found(b):
    follow_ready(b)
    b.perception(1.0, True, False)
    assert b.perception(1.9, True, False).state == State.FOLLOW  # only 0.9 s unseen
    out = b.perception(2.1, True, False)
    assert out.state == State.LOST and out.follow  # follow controller does the search turn
    assert b.perception(3.0, True, True).state == State.FOLLOW


def test_lost_waits_for_the_boss(b):
    """Owner protection: after the search, the robot waits (STOPPED) and keeps the lock."""
    follow_ready(b)
    b.perception(1.0, True, False)
    b.perception(2.0, True, False)
    out = b.perception(10.5, True, False)
    assert out.state == State.STOPPED and not out.request_unlock
    assert b.perception(200.0, False, False).state == State.IDLE  # perception gave up


def test_sit_from_anywhere_and_only_stand_gets_up(b):
    follow_ready(b)
    out = b.command(c("sit"))
    assert out.state == State.SITTING and out.action == "sit" and not out.follow
    for name in ("follow", "stop", "lock_target", "next_mode"):
        assert b.command(c(name)).state == State.SITTING
    out = b.command(c("stand"))
    assert out.state == State.STOPPED and out.action == "stand"  # still the boss's robot


def test_modes(b):
    assert b.command(c("next_mode")).mode == "diagonal"
    assert b.command(c("side_left")).mode == "side_left"
    assert b.command(c("mode:track")).mode == "track"
    assert b.state == State.IDLE  # changing mode never starts motion


def test_keyboard_fallback(b):
    assert b.key("l", 0).state == State.LOCKING
    b.perception(0.1, True, True)
    assert b.key("f", 0.2).state == State.FOLLOW
    assert b.key(" ", 0.3).state == State.STOPPED
    assert b.key("?", 0.4) is None


def test_target_track_gone_returns_to_idle(b):
    follow_ready(b)
    b.command(c("stop"))
    assert b.perception(5.0, target_locked=False, target_visible=False).state == State.IDLE


def test_follow_gestures_set_mode_and_start(b):
    out = b.command(c("follow_diagonal_left"))  # nobody locked yet: lock first
    assert out.request_lock and b.mode == "diagonal_left"
    assert b.perception(0.1, True, True).state == State.FOLLOW
    out = b.command(c("follow_side_right"))
    assert out.state == State.FOLLOW and out.mode == "side_right"
    b.command(c("stop"))
    assert b.command(c("follow_behind")).state == State.FOLLOW


def test_pause_ignores_everything_but_stop_and_unpause(b):
    follow_ready(b)
    assert b.command(c("pause")).state == State.PAUSED
    for name in ("follow_behind", "sit", "heart", "next_mode", "lock_target"):
        out = b.command(c(name))
        assert out.state == State.PAUSED and out.action is None and not out.follow
    assert b.command(c("stop")).state == State.PAUSED  # stop works: it's already still
    assert b.command(c("pause")).state == State.STOPPED  # unpause: safe, still state


def test_tricks_only_when_stopped_and_far_enough(b):
    follow_ready(b)
    b.perception(0.2, True, True, distance=2.0)
    assert b.command(c("heart")).action is None  # following: no tricks
    b.command(c("stop"))
    assert b.command(c("heart")).action == "heart"
    b.perception(0.3, True, True, distance=1.0)
    assert b.command(c("dance")).action is None  # too close
    b.perception(0.4, True, True, distance=2.5)
    assert b.command(c("dance")).action == "dance"


def test_new_keys(b):
    assert b.key("x", 0).state == State.PAUSED
    assert b.key("x", 0.1).state == State.STOPPED
    assert b.key("6", 0.2).mode == "diagonal_left"


def test_ignored_commands_say_why(b):
    b.command(c("sit"))
    b.command(c("follow_behind"))
    assert b.state == State.SITTING
    assert b.last_ignored[0] == "follow_behind" and "thumb up" in b.last_ignored[1]


def test_photo_and_hello(b):
    follow_ready(b)
    assert b.command(c("photo")).action == "photo"  # even while following: robot keeps going
    b.command(c("stop"))
    b.perception(1.0, True, True, distance=2.0)
    assert b.command(c("hello")).action == "hello"  # a trick: stopped and far enough
    b.command(c("sit"))
    assert b.command(c("photo")).action == "photo"  # sitting pose is fine for photos
    b.command(c("stand"))
    b.command(c("pause"))
    assert b.command(c("photo")).action is None  # paused ignores everything


def test_back_up_needs_a_boss_and_ends_by_itself(b):
    out = b.command(c("back_up"))  # nobody locked
    assert out.state == State.IDLE and "lock first" in b.last_ignored[1]
    follow_ready(b)
    b.command(c("stop"))
    b.command(Command("back_up", 1.0))
    assert b.state == State.BACKING and not b.output.follow
    assert b.perception(3.0, True, True).state == State.BACKING
    assert b.perception(6.1, True, True).state == State.STOPPED  # back_up_s = 5 s
    b.command(Command("back_up", 7.0))
    assert b.command(c("follow_behind")).state == State.FOLLOW  # any command ends it
    b.command(Command("back_up", 8.0))
    assert b.command(c("stop")).state == State.STOPPED
