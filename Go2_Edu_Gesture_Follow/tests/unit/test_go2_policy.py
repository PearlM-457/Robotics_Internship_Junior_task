"""The numpy himloco policy: observation layout, history order, quaternion math.

Uses random weights of the right shapes, so it runs without downloading anything.
The real weights are checked in tests/scenarios/test_go2_3d.py (skipped until setup).
"""

import numpy as np
import pytest

from companion.sim.mujoco_go2 import policy as P


@pytest.fixture
def pol(tmp_path):
    rng = np.random.default_rng(0)
    shapes = {
        "estimator.0": (128, 270), "estimator.2": (64, 128), "estimator.4": (19, 64),
        "actor.0": (512, 64), "actor.2": (256, 512), "actor.4": (128, 256), "actor.6": (12, 128),
    }  # fmt: skip
    w = {}
    for k, s in shapes.items():
        w[f"{k}.weight"] = rng.normal(0, 0.05, s).astype(np.float32)
        w[f"{k}.bias"] = np.zeros(s[0], np.float32)
    np.savez(tmp_path / "w.npz", **w)
    return P.HimLocoPolicy(tmp_path / "w.npz")


def test_quat_rotate_inverse():
    q_level = np.array([1.0, 0, 0, 0])
    assert P.quat_rotate_inverse(q_level, np.array([0, 0, -1.0])) == pytest.approx([0, 0, -1])
    s = np.sqrt(0.5)  # 90 deg about z: world +x is body -y
    assert P.quat_rotate_inverse(np.array([s, 0, 0, s]), np.array([1.0, 0, 0])) == pytest.approx(
        [0, -1, 0], abs=1e-9
    )


def test_observation_layout(pol):
    obs = pol.observation(
        np.array([0.5, 0.0, 1.0], np.float32),
        np.array([1.0, 0, 0, 0]),
        np.zeros(3),
        P.DEFAULT_DOF_POS.copy(),
        np.zeros(12, np.float32),
    )
    assert obs.shape == (45,)
    assert obs[:3] == pytest.approx([1.0, 0.0, 0.25])  # commands * [2, 2, 0.25]
    assert obs[6:9] == pytest.approx([0, 0, -1])  # gravity, robot level
    assert obs[9:21] == pytest.approx(np.zeros(12))  # joints at default


def test_history_is_newest_first(pol):
    q = P.DEFAULT_DOF_POS.copy()
    level = np.array([1.0, 0, 0, 0])
    pol.step([0.1, 0, 0], level, np.zeros(3), q, np.zeros(12))
    pol.step([0.3, 0, 0], level, np.zeros(3), q, np.zeros(12))
    assert pol._history[0, 0] == pytest.approx(0.6)  # newest: 0.3 * 2
    assert pol._history[1, 0] == pytest.approx(0.2)
    assert pol._history.shape == (6, 45)


def test_output_is_joint_targets(pol):
    target = pol.step(
        [0, 0, 0], np.array([1.0, 0, 0, 0]), np.zeros(3), P.DEFAULT_DOF_POS.copy(), np.zeros(12)
    )
    assert target.shape == (12,)
    assert np.all(np.abs(target - P.DEFAULT_DOF_POS) < 1.0)
