"""The follow controller in the 2D sim, with pass/fail thresholds (prompt 4).

Thresholds:
  * straight walk, every follow mode: mean position error < 0.3 m (after 3 s start-up);
  * scenarios where the person doesn't walk at the robot: never closer than 0.5 m;
  * scenarios where the person turns into the robot (turn90, u_turn): whenever the person
    is closer than approach_stop_m, the robot never moves towards them ("hold");
  * target lost: within 1 s the robot stops walking (only a slow search turn may continue).
"""

import math

import pytest

from companion.config import load_all
from companion.control.follow_controller import FollowController
from companion.eval.logger import COLUMNS, _row
from companion.eval.metrics import compute_metrics
from companion.sim.runner import SimRunner
from companion.sim.scenarios import make_scenario, start_in_position

FOLLOW_MODES = ["behind", "diagonal", "side_left", "side_right"]


@pytest.fixture(scope="module")
def cfg():
    return load_all()


def run(cfg, scenario, mode, in_position=True):
    off = cfg.modes.modes[mode]
    start = None
    if in_position:
        k = math.radians(cfg.modes.controller.keep_in_view_deg)
        start = start_in_position(mode, off.dx, off.dy, k)
    runner = SimRunner(
        make_scenario(scenario, cfg.default.sim.person_speed, robot_start=start),
        cfg,
        FollowController(cfg.modes, mode),
    )
    runner.run()
    rows = [_row(s) for s in runner.log]
    cols = {
        c: [r[c] if c in ("stop_reason", "mode") else float(r[c] if r[c] != "" else "nan")
            for r in rows]
        for c in COLUMNS
    }  # fmt: skip
    meta = {"scenario": scenario, "mode": mode, "dx": off.dx, "dy": off.dy,
            "translate": off.translate}  # fmt: skip
    return compute_metrics(cols, meta, skip_s=3.0), runner


@pytest.mark.parametrize("mode", FOLLOW_MODES)
def test_straight_walk_error_below_30cm(cfg, mode):
    m, _ = run(cfg, "straight", mode)
    assert m["mean_error"] < 0.3
    assert m["min_distance_m"] >= cfg.safety.min_distance_m


def test_behind_catches_up_from_default_start(cfg):
    m, runner = run(cfg, "straight", "behind", in_position=False)
    late = [s for s in runner.log if s.t > 8.0]
    tx = [s.person.moved(-1.2) for s in late]
    errs = [math.hypot(p.x - s.robot.x, p.y - s.robot.y) for p, s in zip(tx, late, strict=True)]
    assert sum(errs) / len(errs) < 0.3


@pytest.mark.parametrize("scenario", ["stop_and_go", "crossing", "occlusion"])
@pytest.mark.parametrize("mode", FOLLOW_MODES)
def test_keeps_min_distance(cfg, scenario, mode):
    m, _ = run(cfg, scenario, mode)
    assert m["min_distance_m"] >= cfg.safety.min_distance_m


@pytest.mark.parametrize("scenario", ["turn90", "u_turn"])
@pytest.mark.parametrize("mode", FOLLOW_MODES)
def test_never_moves_towards_a_close_person(cfg, scenario, mode):
    _, runner = run(cfg, scenario, mode)
    near = cfg.modes.controller.approach_stop_m
    for s in runner.log:
        if s.distance < near and s.sent is not None:
            dx, dy = s.robot.to_local(s.person.x, s.person.y)
            towards = (s.sent.vx * dx + s.sent.vy * dy) / max(s.distance, 1e-6)
            assert towards <= 0.02, f"t={s.t:.2f}: moving towards a person {s.distance:.2f} m away"


def test_track_mode_keeps_facing_the_person(cfg):
    m, _ = run(cfg, "turn90", "track")
    assert m["mean_error"] < 0.15  # radians


def test_stops_within_1s_of_target_lost(cfg):
    _, runner = run(cfg, "occlusion", "behind")  # target hidden from t = 8 s
    late = [s for s in runner.log if 9.0 <= s.t <= 10.0]
    assert late
    for s in late:
        if s.sent is not None:
            assert (s.sent.vx, s.sent.vy) == (0.0, 0.0)
            assert abs(s.sent.vyaw) <= cfg.safety.search_vyaw_max + 1e-9


def test_search_turn_finds_side_person_again(cfg):
    """Side mode, person stops beside the robot and drops out of view: the search turn
    brings them back into view."""
    _, runner = run(cfg, "straight", "side_right")
    assert runner.log[-1].seen


def run_lidar(cfg, scenario, mode, lidar):
    off = cfg.modes.modes[mode]
    start = start_in_position(mode, off.dx, off.dy, math.radians(40))
    runner = SimRunner(
        make_scenario(scenario, cfg.default.sim.person_speed, robot_start=start),
        cfg,
        FollowController(cfg.modes, mode),
        lidar=lidar,
    )
    runner.run()
    return runner


def _blind(runner):
    """Control cycles where the camera can't see the target, and those where the robot
    still walks with them anyway (only possible with another sensor)."""
    blind = [s for s in runner.log if not s.seen and s.t > 1.0]
    walking = [s for s in blind if s.sent is not None and math.hypot(s.sent.vx, s.sent.vy) > 0.05]
    return len(blind), len(walking)


def test_lidar_keeps_the_person_through_a_side_turn(cfg):
    """Side mode, the person turns towards the robot's side. Camera only: the robot stands,
    blind, and the person walks into it. With the 360 deg LiDAR: the robot keeps tracking,
    backs away when the person comes too close (space behind is free) and keeps them in view."""
    cam = run_lidar(cfg, "turn90", "side_left", lidar=False)
    fused = run_lidar(cfg, "turn90", "side_left", lidar=True)
    cam_blind, cam_walking = _blind(cam)
    fused_blind, fused_walking = _blind(fused)
    assert cam_blind > 50 and cam_walking <= 5
    assert fused_blind < cam_blind / 2
    assert fused.summary().min_distance_m > cam.summary().min_distance_m + 0.1


def test_lidar_straight_side_error(cfg):
    assert run_lidar(cfg, "straight", "side_right", lidar=True).summary().final_distance_m < 1.2
