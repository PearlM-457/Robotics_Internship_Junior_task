"""The live view can draw a frame (no real window: SDL dummy video driver)."""

import os

import pytest

pygame = pytest.importorskip("pygame")


def test_view_draws_a_frame(monkeypatch):
    monkeypatch.setitem(os.environ, "SDL_VIDEODRIVER", "dummy")
    from companion.config import load_all
    from companion.sim.runner import SimRunner, still_controller
    from companion.sim.scenarios import make_scenario
    from companion.sim.view2d import View2D

    cfg = load_all()
    runner = SimRunner(make_scenario("crossing", 0.35), cfg, still_controller)
    view = View2D()
    try:
        for _ in range(200):
            runner.step()
        view.draw(runner, "behind", cfg.modes.modes["behind"], paused=False)
    finally:
        view.close()
