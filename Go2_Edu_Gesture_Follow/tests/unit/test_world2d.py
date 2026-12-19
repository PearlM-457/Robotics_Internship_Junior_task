"""The 2D world: geometry, robot lag and delay, and the fake camera."""

import dataclasses
import math

import pytest

from companion.config import load_all
from companion.interfaces import VelocityCmd
from companion.io.robots import Sim2DRobot
from companion.sim.geometry import Pose2D, wrap_angle
from companion.sim.scenarios import Scenario, SegmentPath
from companion.sim.world2d import World2D


@pytest.fixture
def sim_cfg():
    """Sim config with no noise and no dropouts, so tests are exact."""
    sim = load_all().default.sim
    per = dataclasses.replace(
        sim.perception, noise_pos_m=0.0, noise_heading_rad=0.0, dropout_prob=0.0, delay_s=0.1
    )
    return dataclasses.replace(sim, perception=per, cmd_delay_s=0.1, robot_tau_s=0.3)


def standing_person(x, y, yaw=0.0):
    return lambda t: Pose2D(x, y, yaw)


def world_with(person, sim_cfg, **kw):
    return World2D(Scenario("t", 10.0, person, **kw), sim_cfg, fov_deg=120.0)


def run(world, seconds):
    for _ in range(round(seconds / world.dt)):
        world.step()


# ---------------------------------------------------------------- geometry


def test_wrap_angle():
    assert wrap_angle(3 * math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(-0.5) == pytest.approx(-0.5)


def test_to_local_and_back():
    robot = Pose2D(1.0, 2.0, math.pi / 2)  # facing world +y
    lx, ly = robot.to_local(1.0, 3.0)  # one metre "north" = straight ahead
    assert (lx, ly) == pytest.approx((1.0, 0.0))
    lx, ly = robot.to_local(0.0, 2.0)  # one metre "west" = to the robot's left
    assert (lx, ly) == pytest.approx((0.0, 1.0))
    assert robot.to_world(*robot.to_local(5.0, -1.0)) == pytest.approx((5.0, -1.0))


def test_segment_path():
    path = SegmentPath(
        Pose2D(0, 0, 0), [("walk", 2.0, 1.0), ("turn", math.pi / 2, 1.0), ("walk", 1.0, 1.0)]
    )
    assert path.duration == pytest.approx(4.0)
    assert (path(1.0).x, path(1.0).y) == pytest.approx((1.0, 0.0))
    assert path(2.5).yaw == pytest.approx(math.pi / 4)
    end = path(10.0)
    assert (end.x, end.y, end.yaw) == pytest.approx((2.0, 1.0, math.pi / 2))


# ---------------------------------------------------------------- robot motion


def test_command_delay(sim_cfg):
    w = world_with(standing_person(3, 0), sim_cfg)
    w.set_command(VelocityCmd(0.4, 0, 0, 0))
    run(w, 0.08)  # before the 0.1 s delay
    assert w.vel[0] == 0.0
    run(w, 0.1)
    assert w.vel[0] > 0.0


def test_first_order_lag(sim_cfg):
    w = world_with(standing_person(3, 0), sim_cfg)
    w.set_command(VelocityCmd(0.4, 0, 0, 0))
    run(w, 0.1 + 0.3)  # delay + one time constant -> about 63 %
    assert w.vel[0] / 0.4 == pytest.approx(0.63, abs=0.05)
    run(w, 3.0)
    assert w.vel[0] == pytest.approx(0.4, abs=1e-3)


def test_sideways_moves_left_and_turn_is_counter_clockwise(sim_cfg):
    w = world_with(standing_person(3, 0), sim_cfg)
    w.set_command(VelocityCmd(0, 0.3, 0, 0))
    run(w, 2.0)
    assert w.robot.y > 0.3 and abs(w.robot.x) < 1e-6
    w2 = world_with(standing_person(3, 0), sim_cfg)
    w2.set_command(VelocityCmd(0, 0, 0.5, 0))
    run(w2, 2.0)
    assert w2.robot.yaw > 0.5


def test_sim2d_robot_stop_and_sit(sim_cfg):
    w = world_with(standing_person(3, 0), sim_cfg)
    robot = Sim2DRobot(w)
    robot.send(VelocityCmd(0.4, 0, 0, 0))
    run(w, 1.0)
    robot.sit()
    run(w, 2.0)
    assert w.sitting and abs(w.vel[0]) < 1e-3
    robot.stand()
    assert not w.sitting


# ---------------------------------------------------------------- fake camera


def test_person_ahead_is_seen_in_robot_frame(sim_cfg):
    w = world_with(standing_person(2.0, 0.5, math.pi), sim_cfg)
    run(w, 0.2)
    p = w.perceive()
    assert p is not None
    assert (p.x, p.y) == pytest.approx((2.0, 0.5))
    assert abs(p.heading) == pytest.approx(math.pi)  # facing the robot


def test_detection_is_delayed(sim_cfg):
    w = world_with(standing_person(2.0, 0.0), sim_cfg)
    assert w.perceive() is None  # nothing old enough yet
    run(w, 0.5)
    assert w.perceive().t == pytest.approx(w.t - 0.1, abs=w.dt)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (0.0, 1.0),  # beside the robot: outside the 120 deg view
        (-2.0, 0.0),  # behind
        (9.0, 0.0),  # too far
    ],
)
def test_person_outside_view_is_not_seen(sim_cfg, x, y):
    w = world_with(standing_person(x, y), sim_cfg)
    run(w, 0.3)
    assert w.perceive() is None


def test_scripted_occlusion(sim_cfg):
    w = world_with(standing_person(2.0, 0.0), sim_cfg, occlusions=((0.0, 1.0),))
    run(w, 0.5)
    assert w.perceive() is None
    run(w, 1.0)
    assert w.perceive() is not None


def test_other_person_blocks_line_of_sight(sim_cfg):
    w = world_with(standing_person(3.0, 0.0), sim_cfg, others=(standing_person(1.5, 0.05),))
    run(w, 0.3)
    assert w.perceive() is None
    w2 = world_with(standing_person(3.0, 0.0), sim_cfg, others=(standing_person(1.5, 1.0),))
    run(w2, 0.3)
    assert w2.perceive() is not None
