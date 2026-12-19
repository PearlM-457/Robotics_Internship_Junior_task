"""apps/lidar_check.py finds a box put behind the robot."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps"))


def _rec(folder, pts, yaw=0.0):
    folder.mkdir()
    st = np.zeros((5, 10))
    st[:, 2] = 0.3
    st[:, 9] = yaw
    np.savez(folder / "state.npz", t=np.arange(5.0), state=st)
    np.savez(folder / "cloud_00000.npz", t=0.0, xyz=pts.astype(np.float32))


def test_box_behind_is_found(tmp_path):
    from lidar_check import describe, load, new_points, to_robot

    rng = np.random.default_rng(1)
    wall = np.c_[np.full(500, 3.0), rng.uniform(-2, 2, 500), rng.uniform(0.1, 0.6, 500)]
    box = np.c_[rng.uniform(-1.1, -0.9, 200), rng.uniform(-0.2, 0.2, 200), rng.uniform(0.1, 0.5, 200)]
    _rec(tmp_path / "a", wall)
    _rec(tmp_path / "b", np.r_[wall, box])
    e, _, _ = load(tmp_path / "a")
    w, pos, yaw = load(tmp_path / "b")
    text = describe("odom", to_robot(new_points(e, w), pos, yaw))
    assert "150..180" in text or "-180..-150" in text
    assert "1.0" in text or "0.9" in text or "1.1" in text
