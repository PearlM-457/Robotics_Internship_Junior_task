"""rl_sar go2/himloco policy in numpy, reproducing rl_sar's observation and output exactly.

Reference (rl_sar @ 376d42c): policy/go2/himloco/config.yaml, policy/go2/base.yaml,
library/core/rl_sdk/rl_sdk.cpp (ComputeObservation, ComputeOutput),
library/core/observation_buffer (history, "time" priority, newest first),
src/rl_sim_mujoco.cpp (sensor reading with joint_mapping).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ---- from policy/go2/himloco/config.yaml (training joint order: FL, FR, RL, RR)
NUM_DOF = 12
HISTORY = 6
NUM_OBS = 45
COMMANDS_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
ANG_VEL_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
CLIP_OBS = 100.0
CLIP_ACTIONS = 100.0
ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4, dtype=np.float32)
KP = np.full(NUM_DOF, 40.0, dtype=np.float32)
KD = np.full(NUM_DOF, 1.0, dtype=np.float32)
DEFAULT_DOF_POS = np.array(
    [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float32
)
# training index i <-> MuJoCo sensor/actuator index JOINT_MAPPING[i] (MuJoCo: FR, FL, RR, RL)
JOINT_MAPPING = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
# ---- from policy/go2/base.yaml
SIM_DT = 0.005
DECISION_STEPS = 4  # policy runs every 4 physics steps (50 Hz)
TORQUE_LIMIT = 23.5  # base.yaml value; rl_sar's sim does NOT apply it (ctrlrange does)


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vector v into the body frame of quaternion q (w, x, y, z)."""
    w, xyz = q_wxyz[0], q_wxyz[1:]
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(xyz, v) * w * 2.0
    c = xyz * np.dot(xyz, v) * 2.0
    return a - b + c


class HimLocoPolicy:
    """Stateful walker: feed it the robot state, get joint position targets back."""

    def __init__(self, weights_npz: Path) -> None:
        w = np.load(weights_npz)
        self._est = [(w[f"estimator.{i}.weight"], w[f"estimator.{i}.bias"]) for i in (0, 2, 4)]
        self._act = [(w[f"actor.{i}.weight"], w[f"actor.{i}.bias"]) for i in (0, 2, 4, 6)]
        self.reset()

    def reset(self) -> None:
        self.actions = np.zeros(NUM_DOF, dtype=np.float32)
        self._history: np.ndarray | None = None  # HISTORY x NUM_OBS, row 0 = newest

    @staticmethod
    def _mlp(layers, x: np.ndarray) -> np.ndarray:
        for i, (wt, b) in enumerate(layers):
            x = x @ wt.T + b
            if i < len(layers) - 1:
                x = _elu(x)
        return x

    def observation(
        self,
        cmd: np.ndarray,
        quat_wxyz: np.ndarray,
        gyro: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
    ) -> np.ndarray:
        """One 45-value observation (all joint arrays in training order)."""
        gravity = quat_rotate_inverse(quat_wxyz, np.array([0.0, 0.0, -1.0]))
        obs = np.concatenate([
            cmd * COMMANDS_SCALE,
            gyro * ANG_VEL_SCALE,
            gravity,
            (q - DEFAULT_DOF_POS) * DOF_POS_SCALE,
            dq * DOF_VEL_SCALE,
            self.actions,
        ]).astype(np.float32)  # fmt: skip
        return np.clip(obs, -CLIP_OBS, CLIP_OBS)

    def step(self, cmd, quat_wxyz, gyro, q, dq) -> np.ndarray:
        """Run the policy once; returns joint position targets (training order)."""
        obs = self.observation(np.asarray(cmd, np.float32), quat_wxyz, gyro, q, dq)
        if self._history is None:
            self._history = np.tile(obs, (HISTORY, 1))
        else:
            self._history = np.vstack([obs, self._history[:-1]])
        hist = self._history.reshape(-1)  # newest first, 270 values
        parts = self._mlp(self._est, hist)
        vel, z = parts[:3], parts[3:19]
        z = z / max(np.linalg.norm(z), 1e-12)
        act = self._mlp(self._act, np.concatenate([hist[:NUM_OBS], vel, z]))
        self.actions = np.clip(act, -CLIP_ACTIONS, CLIP_ACTIONS).astype(np.float32)
        return self.actions * ACTION_SCALE + DEFAULT_DOF_POS
