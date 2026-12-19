"""Back-up gesture: moves only when the LiDAR shows free space behind the robot."""

from companion.behaviour.state_machine import Behaviour, State
from companion.config import load_all
from companion.control.follow_controller import FollowController
from companion.interfaces import Command, Person
from companion.pipeline import BehaviourController


def setup():
    cfg = load_all()
    b = Behaviour(back_up_s=5.0)
    ctrl = BehaviourController(b, FollowController(cfg.modes, "behind"))
    b.command(Command("lock_target", 0.0))
    b.perception(0.0, True, True)  # -> STOPPED with a boss
    b.command(Command("back_up", 0.1))
    return cfg, b, ctrl


PERSON = Person(1.5, 0.0, 3.14, 0.9, 1, 0.1)


def test_backs_up_when_clear():
    cfg, b, ctrl = setup()
    ctrl.set_rear_clearance(2.0)
    v = ctrl(PERSON, 0.2)
    assert v.vx == -cfg.modes.controller.back_off_speed and v.vy == 0 and v.vyaw == 0
    assert b.state == State.BACKING


def test_refuses_without_lidar_or_with_something_behind():
    _, b, ctrl = setup()
    v = ctrl(PERSON, 0.2)  # no LiDAR reading at all
    assert (v.vx, v.vy, v.vyaw) == (0.0, 0.0, 0.0)
    assert b.state == State.STOPPED and "no LiDAR" in b.last_ignored[1]
    _, b, ctrl = setup()
    ctrl.set_rear_clearance(0.3)  # a wall 0.3 m behind
    assert ctrl(PERSON, 0.2).vx == 0.0 and "behind me" in b.last_ignored[1]
