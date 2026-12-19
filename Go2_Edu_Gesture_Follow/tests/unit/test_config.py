"""Config files load, and bad values are rejected."""

import shutil
from pathlib import Path

import pytest
import yaml

from companion.config import CONFIG_DIR, ConfigError, load_all, load_modes, load_safety


def test_all_configs_load():
    cfg = load_all()
    assert cfg.safety.vx_max == pytest.approx(0.4)
    assert cfg.safety.vy_max == pytest.approx(0.3)
    assert cfg.safety.vyaw_max == pytest.approx(0.6)
    assert cfg.safety.watchdog_s == pytest.approx(0.5)
    assert cfg.safety.min_distance_m == pytest.approx(0.5)
    assert cfg.safety.lost_target_stop_s == pytest.approx(1.0)
    assert set(cfg.modes.modes) == {
        "track",
        "behind",
        "diagonal",
        "diagonal_left",
        "side_left",
        "side_right",
    }
    assert cfg.modes.modes["behind"].dx < 0  # behind = negative dx
    assert cfg.modes.modes["side_left"].dy > 0  # left = positive dy
    assert cfg.modes.modes["track"].translate is False


@pytest.fixture
def config_copy(tmp_path: Path) -> Path:
    """A writable copy of configs/ so tests can break it."""
    dst = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, dst)
    return dst


def _edit(path: Path, **changes):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.mark.parametrize(
    "changes",
    [
        {"vx_max": -0.4},  # negative
        {"vx_max": 4.0},  # typo above the hard ceiling
        {"vyaw_max": float("nan")},  # not finite
        {"watchdog_s": "0.5"},  # string, not a number
        {"vx_maxx": 0.4},  # unknown key (typo)
    ],
)
def test_bad_safety_values_rejected(config_copy, changes):
    path = config_copy / "safety.yaml"
    _edit(path, **changes)
    with pytest.raises(ConfigError):
        load_safety(path)


def test_unknown_default_mode_rejected(config_copy):
    path = config_copy / "modes.yaml"
    _edit(path, default_mode="sideways")
    with pytest.raises(ConfigError):
        load_modes(path)


def test_watchdog_shorter_than_control_period_rejected(config_copy):
    _edit(config_copy / "safety.yaml", watchdog_s=0.05)  # 20 Hz loop -> needs >= 0.1 s
    with pytest.raises(ConfigError):
        load_all(config_copy)
