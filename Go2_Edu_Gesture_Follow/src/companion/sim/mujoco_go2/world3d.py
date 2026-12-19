"""World3D: the Go2 in MuJoCo, walking with himloco, plus walking people.

It is a drop-in replacement for World2D (same attributes and methods), so SimRunner,
SafeMove, the follow controller and the metrics work unchanged:
  * set_command(VelocityCmd) -> after cmd_delay_s, becomes the policy's velocity command;
  * step() advances dt (0.02 s) = one policy decision = 4 physics steps of 5 ms;
  * robot / vel come from the simulated body, not from a kinematic model;
  * perceive() is still the geometric fake camera of World2D (same FOV, noise, delay);
  * render_head() returns what the Go2's front camera sees (for YOLO later).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import mujoco
import numpy as np

from companion.config import SimConfig
from companion.sim.geometry import Pose2D
from companion.sim.mujoco_go2 import policy as P
from companion.sim.mujoco_go2.assets import ASSET_DIR, is_ready, model_xml, policy_npz
from companion.sim.scenarios import Scenario
from companion.sim.world2d import World2D

log = logging.getLogger(__name__)

STAND_HEIGHT = 0.30  # base height when starting [m]
SETTLE_S = 1.0  # policy runs with a zero command this long before t = 0 [s]
HEAD_CAMERA = {"pos": [0.326, 0.0, 0.043], "xyaxes": [0, -1, 0, 0, 0, 1]}  # Go2 front camera
PERSON_RGBA = [0.14, 0.43, 0.78, 1.0]
OTHER_RGBA = [0.6, 0.6, 0.6, 1.0]


def build_model(
    scenario: Scenario,
    hfov_deg: float,
    asset_dir: Path = ASSET_DIR,
    width: int = 640,
    height: int = 480,
) -> mujoco.MjModel:
    """Go2 + floor + light + one mocap body per person + a head camera."""
    spec = mujoco.MjSpec.from_file(str(model_xml(asset_dir)))
    spec.meshdir = str(asset_dir / "assets")
    spec.option.timestep = P.SIM_DT
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(width, 1280), max(height, 720)
    wb = spec.worldbody
    tex = spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=300,
        height=300,
        rgb1=[0.85, 0.85, 0.82],
        rgb2=[0.75, 0.75, 0.72],
    )
    spec.add_material(name="floor", textures=["", tex.name], texrepeat=[10, 10], texuniform=True)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor")
    wb.add_light(
        pos=[0, 0, 4],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.7, 0.7, 0.7],
    )

    sky = spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=512,
        height=512,
        rgb1=[0.55, 0.7, 0.85],
        rgb2=[0.95, 0.95, 0.95],
    )
    del sky  # a skybox texture is used automatically

    def person(name: str, rgba: list[float]) -> None:
        """A simple 1.75 m stick person (legs, body, arms, head), facing +x."""
        b = wb.add_body(name=name, mocap=True)
        cap = {"type": mujoco.mjtGeom.mjGEOM_CAPSULE, "contype": 0, "conaffinity": 0}
        skin = [0.85, 0.7, 0.6, 1.0]
        dark = [0.2, 0.2, 0.25, 1.0]
        for side in (-1, 1):
            b.add_geom(
                fromto=[0, side * 0.1, 0.06, 0, side * 0.1, 0.88],
                size=[0.075, 0, 0],
                rgba=dark,
                **cap,
            )  # leg
            b.add_geom(
                fromto=[0, side * 0.24, 1.42, 0.02, side * 0.27, 0.88],
                size=[0.05, 0, 0],
                rgba=rgba,
                **cap,
            )  # arm
        b.add_geom(fromto=[0, 0, 0.95, 0, 0, 1.38], size=[0.17, 0, 0], rgba=rgba, **cap)  # body
        b.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.11, 0, 0],
            pos=[0, 0, 1.64],
            contype=0,
            conaffinity=0,
            rgba=skin,
        )  # head

    person("person", PERSON_RGBA)
    for i in range(len(scenario.others)):
        person(f"other{i}", OTHER_RGBA)

    fovy = 2 * math.degrees(math.atan(math.tan(math.radians(hfov_deg) / 2) * height / width))
    spec.body("base_link").add_camera(name="head", fovy=fovy, **HEAD_CAMERA)
    return spec.compile()


class World3D(World2D):
    """Go2 in MuJoCo. Same interface as World2D."""

    def __init__(
        self,
        scenario: Scenario,
        sim: SimConfig,
        fov_deg: float,
        seed: int = 0,
        asset_dir: Path = ASSET_DIR,
    ) -> None:
        if not is_ready(asset_dir):
            raise FileNotFoundError(
                "Go2 sim assets missing: run `python apps/setup_go2_sim.py` once."
            )
        if abs(sim.dt - P.SIM_DT * P.DECISION_STEPS) > 1e-9:
            raise ValueError(f"sim.dt must be {P.SIM_DT * P.DECISION_STEPS} for the 3D Go2")
        self.model = build_model(scenario, fov_deg, asset_dir)
        self.data = mujoco.MjData(self.model)
        self.policy = P.HimLocoPolicy(policy_npz(asset_dir))
        self._mocap = {"person": self.model.body("person").mocapid[0]}
        for i in range(len(scenario.others)):
            self._mocap[f"other{i}"] = self.model.body(f"other{i}").mocapid[0]
        n = P.NUM_DOF
        self._quat_adr, self._gyro_adr = 3 * n, 3 * n + 4
        self._renderer: mujoco.Renderer | None = None
        super().__init__(scenario, sim, fov_deg, seed)  # sets t, robot, history, ...
        self._place_robot(scenario.robot_start)
        self._update_people()
        self._settle()

    # ------------------------------------------------------------------ setup

    def _place_robot(self, start: Pose2D) -> None:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3] = [start.x, start.y, STAND_HEIGHT]
        d.qpos[3:7] = [math.cos(start.yaw / 2), 0, 0, math.sin(start.yaw / 2)]
        # qpos joint order follows the body tree (FL, FR, RL, RR) = training order
        d.qpos[7:19] = P.DEFAULT_DOF_POS
        mujoco.mj_forward(self.model, d)

    def _settle(self) -> None:
        """Let the policy stand the robot up with a zero command before t = 0."""
        for _ in range(int(SETTLE_S / (P.SIM_DT * P.DECISION_STEPS))):
            self._decide_and_simulate(np.zeros(3, np.float32))
        self._read_pose()
        self._history.clear()
        self._history.append(self.snapshot())

    # ------------------------------------------------------------------ physics

    def _joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        s, n = self.data.sensordata, P.NUM_DOF
        return s[P.JOINT_MAPPING].astype(np.float32), s[P.JOINT_MAPPING + n].astype(np.float32)

    def _decide_and_simulate(self, cmd: np.ndarray) -> None:
        s = self.data.sensordata
        q, dq = self._joint_state()
        quat = s[self._quat_adr : self._quat_adr + 4]
        gyro = s[self._gyro_adr : self._gyro_adr + 3]
        target = self.policy.step(cmd, quat, gyro, q, dq)
        for _ in range(P.DECISION_STEPS):
            q, dq = self._joint_state()
            # like rl_sar's SetCommand: plain PD, no extra clamp; MuJoCo applies each motor's
            # own ctrlrange from go2.xml (hip/thigh 23.7 N*m, calf 45.43 N*m)
            self.data.ctrl[P.JOINT_MAPPING] = P.KP * (target - q) - P.KD * dq
            mujoco.mj_step(self.model, self.data)

    def _read_pose(self) -> None:
        d = self.data
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.robot = Pose2D(float(d.qpos[0]), float(d.qpos[1]), yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w = d.qvel[0], d.qvel[1]
        self.vel = (c * vx_w + s * vy_w, -s * vx_w + c * vy_w, float(d.qvel[5]))

    def _update_people(self) -> None:
        def put(name: str, pose: Pose2D) -> None:
            i = self._mocap[name]
            self.data.mocap_pos[i] = [pose.x, pose.y, 0.0]
            self.data.mocap_quat[i] = [math.cos(pose.yaw / 2), 0, 0, math.sin(pose.yaw / 2)]

        put("person", self.person)
        for i, pose in enumerate(self.others):
            put(f"other{i}", pose)

    def step(self) -> None:
        """Advance one policy decision (dt = 0.02 s)."""
        while self._pending and self._pending[0][0] <= self.t + 1e-9:
            self._target = self._pending.popleft()[1]
        c = self._target
        if self.trick is not None and self.t >= self.trick[1]:
            self.trick = None
        busy = self.sitting or self.trick is not None
        cmd = np.zeros(3, np.float32) if busy else np.array([c.vx, c.vy, c.vyaw], np.float32)
        self._update_people()
        self._decide_and_simulate(cmd)
        self.t += self.dt
        self._read_pose()
        self._history.append(self.snapshot())

    @property
    def fallen(self) -> bool:
        """True if the body has tipped over (base low or tilted more than 60 deg)."""
        up = self.data.xmat[self.model.body("base_link").id].reshape(3, 3)[2, 2]
        return self.data.qpos[2] < 0.15 or up < 0.5

    # ------------------------------------------------------------------ camera image

    def render_head(self, width: int = 640, height: int = 480) -> np.ndarray:
        """RGB image (H x W x 3, uint8) from the Go2's front camera."""
        if self._renderer is None or self._renderer.width != width:
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera="head")
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
