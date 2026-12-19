"""The 3D Go2 (MuJoCo + himloco). Skipped until `python apps/setup_go2_sim.py` was run."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from companion.config import load_all  # noqa: E402
from companion.control.follow_controller import FollowController  # noqa: E402
from companion.interfaces import VelocityCmd  # noqa: E402
from companion.sim.mujoco_go2.assets import is_ready  # noqa: E402
from companion.sim.runner import SimRunner  # noqa: E402
from companion.sim.scenarios import make_scenario, start_in_position  # noqa: E402

pytestmark = pytest.mark.skipif(not is_ready(), reason="run apps/setup_go2_sim.py first")


@pytest.fixture(scope="module")
def cfg():
    return load_all()


def world(cfg, scenario="straight", start=None):
    from companion.sim.mujoco_go2.world3d import World3D

    sc = make_scenario(scenario, cfg.default.sim.person_speed, robot_start=start)
    return sc, World3D(sc, cfg.default.sim, cfg.default.camera.hfov_go2_deg)


def test_stands_and_walks_forward(cfg):
    _, w = world(cfg)
    assert not w.fallen
    w.set_command(VelocityCmd(0.3, 0.0, 0.0, w.t))
    vs = []
    for _ in range(200):  # 4 s
        w.step()
        vs.append(w.vel[0])
    assert not w.fallen
    assert 0.2 < np.mean(vs[100:]) < 0.35  # himloco: about -10 % vs command (sim2real report)


def test_follows_behind_in_3d(cfg):
    off = cfg.modes.modes["behind"]
    start = start_in_position("behind", off.dx, off.dy, math.radians(40))
    sc, w = world(cfg, "straight", start)
    runner = SimRunner(sc, cfg, FollowController(cfg.modes, "behind"), world=w)
    summary = runner.run()
    assert not w.fallen
    assert summary.min_distance_m >= cfg.safety.min_distance_m
    assert summary.final_distance_m < 1.6  # kept up with the person
