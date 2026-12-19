"""The live pipeline's 3D world: a webcam person in front, the MuJoCo Go2 follows."""

import pytest

pytest.importorskip("mujoco")

from companion.config import load_all  # noqa: E402
from companion.sim.mujoco_go2.assets import is_ready  # noqa: E402

pytestmark = pytest.mark.skipif(not is_ready(), reason="run apps/setup_go2_sim.py first")


def test_go2_walks_towards_a_live_person():
    from companion.behaviour.state_machine import Behaviour
    from companion.control.follow_controller import FollowController
    from companion.interfaces import Command
    from companion.pipeline import BehaviourController, LivePerson, make_live_world3d
    from companion.sim.geometry import Pose2D
    from companion.sim.runner import SimRunner

    cfg = load_all()
    person = LivePerson()
    world = make_live_world3d(person, cfg, Pose2D(0.0, 0.0, 0.0))
    behaviour = Behaviour()
    ctrl = BehaviourController(behaviour, FollowController(cfg.modes, "behind"))
    runner = SimRunner(world.scenario, cfg, ctrl, world=world)
    behaviour.command(Command("follow_behind", 0.0))
    behaviour.perception(0.0, True, True)
    x0 = world.robot.x
    for _i in range(150):  # 3 s; the person stands 3 m in front
        person.update(3.0, 0.0, world.t)
        person.hidden = False  # the app does this when the webcam sees you
        behaviour.perception(world.t, True, True)
        runner.step()
    assert not world.fallen
    assert world.robot.x > x0 + 0.3  # walked towards the person (stops 1.2 m behind)
    world.close()
