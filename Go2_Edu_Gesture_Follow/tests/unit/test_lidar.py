"""LiDAR person candidates and camera + LiDAR fusion."""

import math

import numpy as np
import pytest

from companion.interfaces import Person
from companion.perception.fusion import TargetFusion
from companion.perception.lidar_people import (
    Candidate,
    cluster,
    detect_people,
    horizontal_slice,
    people_from_slice,
)


def arc(cx, cy, r=0.15, n=12, z=0.0):
    """Points on the near side of a circle (what a LiDAR sees of a leg or torso)."""
    a0 = math.atan2(cy, cx) + math.pi
    return np.array([[cx + r * math.cos(a0 + t), cy + r * math.sin(a0 + t), z]
                     for t in np.linspace(-1.0, 1.0, n)])  # fmt: skip


def test_slice_and_cluster():
    pts = np.vstack([arc(2, 0, z=0.5), arc(2, 2, z=0.5), arc(3, -1, z=2.0)])  # last: too high
    xy = horizontal_slice(pts, 0.3, 0.9)
    assert len(xy) == 24
    assert len(cluster(xy)) == 2


def test_two_legs_merge_into_one_person():
    legs = np.vstack([arc(2.0, 0.12, r=0.06)[:, :2], arc(2.0, -0.12, r=0.06)[:, :2]])
    people = people_from_slice(legs)
    assert len(people) == 1 and people[0].x == pytest.approx(2.0, abs=0.1)


def test_wall_is_not_a_person():
    wall = np.array([[1.5, y] for y in np.linspace(-2, 2, 80)])
    assert people_from_slice(wall) == []


def test_detect_people_corrects_for_body_surface():
    torso = arc(2.0, 0.0, r=0.17, z=-0.32 + 1.0)
    c = detect_people(torso)[0]
    assert c.x == pytest.approx(2.0, abs=0.06)  # centre, not the near surface (~1.85 m)


def cam(x, y, t, tid=4):
    return Person(x=x, y=y, heading=0.0, confidence=0.9, track_id=tid, t=t)


def test_fusion_keeps_target_when_camera_loses_it():
    f = TargetFusion(lost_s=1.0)
    for i in range(10):  # person in view, LiDAR agrees
        out = f.update(cam(2.0, 0.5, i * 0.1), [Candidate(2.02, 0.5, 0.3, 20)], i * 0.1)
    assert out.track_id == 4 and f.source == "camera+lidar"
    for i in range(10, 30):  # beside the robot: camera blind, LiDAR still sees them
        out = f.update(None, [Candidate(2.0, 0.5 + 0.02 * (i - 10), 0.3, 20)], i * 0.1)
    assert out is not None and f.source == "lidar"
    assert out.y == pytest.approx(0.9, abs=0.1)


def test_fusion_ignores_far_candidates_and_times_out():
    f = TargetFusion(gate_m=0.7, lost_s=1.0)
    f.update(cam(2.0, 0.0, 0.0), [], 0.0)
    out = None
    for i in range(1, 16):
        out = f.update(None, [Candidate(5.0, 3.0, 0.3, 20)], i * 0.1)  # someone else, far
    assert out is None


def test_fake_lidar_sees_all_around(sim_cfg_lidar):
    from companion.sim.geometry import Pose2D
    from companion.sim.scenarios import Scenario
    from companion.sim.world2d import World2D

    w = World2D(Scenario("t", 5.0, lambda t: Pose2D(-1.5, 0.0, 0.0)), sim_cfg_lidar, 120.0)
    people = detect_people(w.lidar_points())
    assert len(people) == 1 and people[0].x == pytest.approx(-1.5, abs=0.1)  # behind the robot
    assert w.perceive() is None  # the camera can't see behind


@pytest.fixture
def sim_cfg_lidar():
    from companion.config import load_all

    return load_all().default.sim


def test_rear_clearance():
    from companion.perception.lidar_people import rear_clearance

    z = -0.32 + 0.5
    assert rear_clearance(np.zeros((0, 3))) == float("inf")
    wall = np.array([[-1.0, y, z] for y in np.linspace(-0.5, 0.5, 11)])
    assert rear_clearance(wall) == pytest.approx(0.65)  # 1.0 m minus half the body
    side = np.array([[-0.5, 1.0, z], [0.0, -0.8, z]])  # beside the robot, not behind
    assert rear_clearance(side) == float("inf")
