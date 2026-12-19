"""Every scenario runs headless to the end without crashing.

With the 'still' controller the robot stands where it starts, so we can also check the
scenario itself: the person really walks away, and blocking events really happen.
Real pass/fail thresholds for following arrive with the controller (prompt 4).
"""

import pytest

from companion.config import load_all
from companion.sim.runner import SimRunner, still_controller
from companion.sim.scenarios import SCENARIOS, make_scenario


@pytest.fixture(scope="module")
def cfg():
    return load_all()


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_runs_headless(cfg, name):
    runner = SimRunner(make_scenario(name, cfg.default.sim.person_speed), cfg, still_controller)
    summary = runner.run()
    assert summary.duration_s >= runner.world.scenario.duration
    assert len(runner.log) > 100
    assert runner.world.robot.x == pytest.approx(0.0, abs=1e-6)  # still controller: no motion


def test_occlusion_scenario_hides_target(cfg):
    runner = SimRunner(make_scenario("occlusion", 0.35), cfg, still_controller)
    runner.run()
    hidden = [s.t for s in runner.log if not s.seen]
    assert hidden and min(hidden) >= 8.0 - 1e-6


def test_crossing_person_hides_target_briefly(cfg):
    runner = SimRunner(make_scenario("crossing", 0.35), cfg, still_controller)
    runner.run()
    hidden = [s.t for s in runner.log if not s.seen]
    assert hidden and 6.0 < min(hidden) < 9.0


def test_safety_blocks_when_target_is_lost(cfg):
    """Person walks out of range at 1.2 m/s: SafeMove must report target_lost."""
    runner = SimRunner(make_scenario("too_fast", 0.35), cfg, still_controller)
    summary = runner.run()
    assert summary.stops.get("target_lost", 0) > 0
