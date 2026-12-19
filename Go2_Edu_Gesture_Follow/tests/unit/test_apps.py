"""Every app's command line parses (catches missing options before anyone runs them)."""

import importlib.util
import sys
from pathlib import Path

import pytest

APPS = Path(__file__).resolve().parents[2] / "apps"


def load(name):
    spec = importlib.util.spec_from_file_location(name, APPS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("app", "argv"),
    [
        (
            "run_pipeline",
            ["--source", "webcam", "--robot", "go2", "--interface", "eth0", "--dry-run"],
        ),
        ("run_pipeline", ["--source", "video:x.mp4", "--robot", "sim2d", "--headless"]),
        ("run_sim2d", ["--scenario", "turn90", "--mode", "side_left", "--lidar", "--headless"]),
        ("run_sim3d", ["--scenario", "straight", "--mode", "behind", "--camera"]),
        ("run_sim2d", ["--scenario", "crossing", "--lidar", "2d", "--headless"]),
        ("record_hand_shapes", ["--labels", "forward", "none", "--seconds", "5"]),
        ("train_hand_shapes", ["--labels", "none", "forward"]),
        (
            "run_pipeline",
            ["--source", "webcam", "--robot", "sim3d", "--dog-start", "1.5", "--lidar", "2d"],
        ),
    ],
)
def test_app_arguments_parse(monkeypatch, app, argv):
    if app == "run_sim3d":
        pytest.importorskip("mujoco")
    monkeypatch.setattr(sys, "argv", [app, *argv])
    args = load(app).parse_args()
    assert args is not None
    if "--lidar" in argv:
        i = argv.index("--lidar")
        nxt = argv[i + 1] if i + 1 < len(argv) else "--"
        assert args.lidar == (nxt if nxt in ("2d", "3d") else "config")


def test_max_speed_only_lowers_the_limits():
    from companion.config import load_all

    app = load("run_pipeline")
    cfg = load_all()
    slow = app.slower(cfg, 0.15)
    assert slow.safety.v_total_max == 0.15 and slow.safety.vx_max == 0.15
    assert slow.safety.vyaw_max == cfg.safety.vyaw_max  # turning untouched
    fast = app.slower(cfg, 5.0)  # asking for more changes nothing
    assert fast.safety.v_total_max == cfg.safety.v_total_max
    assert app.slower(cfg, None) is cfg
