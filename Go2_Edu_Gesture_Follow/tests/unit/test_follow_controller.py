"""Follow controller math: target point, turning, deadband, approach limit, smoothing."""

import math

import pytest

from companion.config import ModeOffset, load_modes
from companion.control.follow_controller import FollowController, target_point, yaw_goal
from companion.interfaces import Person


@pytest.fixture
def modes():
    return load_modes()


def person(x, y, heading=0.0, t=0.0):
    return Person(x=x, y=y, heading=heading, confidence=0.9, track_id=1, t=t)


def settle(ctrl, p, t_end=5.0, dt=0.05):
    """Call the controller with the same person until speeds settle (rate limit ramps up)."""
    cmd = None
    t = 0.0
    while t <= t_end:
        cmd = ctrl(Person(p.x, p.y, p.heading, p.confidence, p.track_id, t), t)
        t += dt
    return cmd


# ---------------------------------------------------------------- pure math


@pytest.mark.parametrize(
    ("px", "py", "heading", "dx", "dy", "expected"),
    [
        (2.0, 0.0, 0.0, -1.2, 0.0, (0.8, 0.0)),  # behind a person walking away
        (2.0, 0.0, math.pi, -1.2, 0.0, (3.2, 0.0)),  # person faces us: "behind" is beyond them
        (1.0, 0.0, 0.0, 0.0, 0.8, (1.0, 0.8)),  # side_left: on the person's left
        (1.0, 0.0, 0.0, 0.0, -0.8, (1.0, -0.8)),  # side_right
        (0.0, 2.0, math.pi / 2, -1.0, 0.0, (0.0, 1.0)),  # person to our left, walking left
    ],
)
def test_target_point(px, py, heading, dx, dy, expected):
    assert target_point(px, py, heading, ModeOffset(dx, dy, True)) == pytest.approx(expected)


def test_face_modes_turn_towards_person():
    assert yaw_goal("behind", 0.4, 2.0, math.radians(40)) == pytest.approx(0.4)


def test_side_modes_stay_parallel_but_keep_person_in_view():
    k = math.radians(40)
    # person straight left (90 deg), walking the same way as us (heading 0):
    # parallel would put them at 90 deg, so turn until they are 40 deg off the nose
    assert yaw_goal("side_right", math.pi / 2, 0.0, k) == pytest.approx(math.radians(50))
    # person 20 deg off, walking 10 deg left: parallel is fine
    assert yaw_goal("side_right", math.radians(20), math.radians(10), k) == pytest.approx(
        math.radians(10)
    )


# ---------------------------------------------------------------- controller


def test_no_person_or_stale_person_means_zero(modes):
    c = FollowController(modes, "behind")
    assert c(None, 0.0) == (c(None, 0.0))  # zero, twice
    cmd = c(person(3.0, 0.0, t=0.0), 1.5)  # measured 1.5 s ago > stale_s (1.0)
    assert (cmd.vx, cmd.vy, cmd.vyaw) == (0.0, 0.0, 0.0)


def test_behind_moves_forward_when_person_is_far(modes):
    cmd = settle(FollowController(modes, "behind"), person(3.0, 0.0))
    assert cmd.vx > 0.3 and abs(cmd.vy) < 1e-6 and abs(cmd.vyaw) < 1e-6


def test_deadband_when_already_in_place(modes):
    cmd = settle(FollowController(modes, "behind"), person(1.25, 0.0))  # 0.05 m from the spot
    assert (cmd.vx, cmd.vy) == (0.0, 0.0)


def test_track_mode_only_turns(modes):
    cmd = settle(FollowController(modes, "track"), person(2.0, 1.0))  # person to the left
    assert cmd.vx == 0.0 and cmd.vy == 0.0 and cmd.vyaw > 0


def test_side_left_moves_up_beside_the_person(modes):
    cmd = settle(FollowController(modes, "side_left"), person(2.0, 0.0))
    assert cmd.vx > 0 and cmd.vy > 0  # forward and to the left


def test_rate_limit_on_first_command(modes):
    c = FollowController(modes, "behind")
    c(person(5.0, 0.0, t=0.0), 0.0)
    cmd = c(person(5.0, 0.0, t=0.05), 0.05)
    assert cmd.vx <= modes.controller.accel_lin * 0.05 + 1e-9


def test_never_walks_towards_a_close_person(modes):
    # person 0.6 m ahead and facing us: "behind them" is on the far side
    cmd = settle(FollowController(modes, "behind"), person(0.6, 0.0, heading=math.pi))
    assert cmd.vx <= 0.0  # may back away, never approach


def test_set_mode_rejects_unknown(modes):
    with pytest.raises(ValueError):
        FollowController(modes, "behind").set_mode("sideways")


# ---------------------------------------------------------------- close person, search


def test_hold_stands_still_when_person_is_close(modes):
    # person 0.6 m ahead walking towards us: hold = no walking at all, may still turn
    cmd = settle(FollowController(modes, "side_left"), person(0.6, 0.1, heading=math.pi))
    assert (cmd.vx, cmd.vy) == (0.0, 0.0)


def test_back_off_steps_back_slowly(modes):
    import dataclasses

    ctl = dataclasses.replace(modes.controller, on_approach="back_off")
    m = dataclasses.replace(modes, controller=ctl)
    cmd = settle(FollowController(m, "behind"), person(0.5, 0.0, heading=math.pi))
    assert -ctl.back_off_speed - 1e-9 <= cmd.vx < 0  # backs away, slowly
    assert abs(cmd.vy) < 1e-6


def test_search_turns_towards_last_seen_side(modes):
    c = FollowController(modes, "behind")
    settle(c, person(2.0, 1.0), t_end=1.0)  # seen to the left
    cmd = None
    for i in range(40):  # then nobody for 2 s
        cmd = c(None, 1.05 + 0.05 * i)
    assert (cmd.vx, cmd.vy) == (0.0, 0.0)
    assert cmd.vyaw == pytest.approx(modes.controller.search_vyaw)


def test_search_stops_after_search_max(modes):
    c = FollowController(modes, "behind")
    settle(c, person(2.0, -1.0), t_end=1.0)
    cmd = None
    for i in range(int(12 / 0.05)):
        cmd = c(None, 1.05 + 0.05 * i)
    assert cmd.vyaw == 0.0


def test_back_off_only_if_clear(modes):
    c = FollowController(modes, "behind")  # default on_approach: back_off_if_clear
    close = person(0.5, 0.0, heading=math.pi)
    c.set_rear_clearance(None)  # no LiDAR: hold
    cmd = settle(c, close)
    assert (cmd.vx, cmd.vy) == (0.0, 0.0)
    c = FollowController(modes, "behind")
    c.set_rear_clearance(0.3)  # wall close behind: hold
    assert settle(c, close).vx == 0.0
    c = FollowController(modes, "behind")
    c.set_rear_clearance(2.0)  # free behind: step back, slowly
    cmd = settle(c, close)
    assert -modes.controller.back_off_speed - 1e-9 <= cmd.vx < 0 and abs(cmd.vy) < 1e-6


def test_behind_ignores_the_facing_guess(modes):
    # robot day 2026-12-17: the facing guess flipped between "towards" and "away" while the
    # person faced the robot; in behind mode that must not change where the robot goes
    away, towards = FollowController(modes, "behind"), FollowController(modes, "behind")
    a = towards_cmd = None
    for i in range(10):
        t = i * 0.2
        a = away(person(3.0, 0.0, heading=0.0, t=t), t)
        towards_cmd = towards(person(3.0, 0.0, heading=math.pi, t=t), t)
    assert abs(a.vx - towards_cmd.vx) < 1e-9 and abs(a.vy - towards_cmd.vy) < 1e-9
    assert a.vx > 0 and abs(a.vy) < 1e-6  # straight towards the person


def test_jittery_side_position_does_not_make_zigzag_steps(modes):
    ctrl = FollowController(modes, "behind")
    vys = []
    for i in range(40):  # 0.25 m left/right jitter every frame, ~4 frames per second
        t = i * 0.25
        y = 0.25 if i % 2 else -0.25
        vys.append(ctrl(person(3.0, y, heading=0.0, t=t), t).vy)
    late = vys[10:]
    assert max(abs(v) for v in late) < 0.12  # unfiltered it steps much harder each way


def test_person_facing_the_robot_in_diagonal_mode_means_keep_distance(modes):
    ctrl = FollowController(modes, "diagonal")
    for i in range(10):
        t = i * 0.2
        cmd = ctrl(person(3.0, 0.0, heading=math.pi, t=t), t)
    assert cmd.vx > 0 and abs(cmd.vy) < 1e-6  # straight in, not walking around the person
