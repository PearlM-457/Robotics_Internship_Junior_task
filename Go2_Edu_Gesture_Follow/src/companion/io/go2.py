"""Real Go2 adapters (unitree_sdk2_python). PREPARED, NOT RUN: gates V1-V3 (docs/APPROVALS.md).

Runs only in .venv-wsl or on the lab Ubuntu machine (needs cyclonedds 0.10.2).

  * Go2CameraSource  (V1, read-only): front camera JPEGs via VideoClient.
  * Go2StateRecorder (V1, read-only): SportModeState + LiDAR point clouds.
  * Go2Robot         (V2/V3, MOVES THE ROBOT): SportClient Move / StopMove / StandUp / StandDown.

THE TRIPLE LOCK (CLAUDE.md §2) for anything that moves the robot: `arm_go2()` must
return True, which needs the `--robot go2` flag, GO2_ARMED=1 in the environment, and the
operator typing ARM after the active speed limits are printed. `--dry-run` connects
and prints every command but never sends motion.

API references (unitree_sdk2_python examples): example/go2/front_camera/camera_opencv.py,
example/go2/high_level/go2_sport_client.py. Our DDS notes: sim2real troubleshooting T-08
(multicast / interface), T-09 (cyclonedds).
"""

from __future__ import annotations

import atexit
import logging
import os
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from companion.interfaces import Frame, VelocityCmd

if TYPE_CHECKING:
    from companion.config import SafetyConfig

log = logging.getLogger(__name__)
_DDS_READY = False


def init_dds(interface: str) -> None:
    """Connect DDS on the network interface wired to the Go2 (e.g. 'eth0', 'enp3s0')."""
    global _DDS_READY
    if _DDS_READY:
        return
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(0, interface)
    _DDS_READY = True
    log.info("DDS initialised on %s", interface)


def arm_go2(robot_flag: str, limits: SafetyConfig, ask=input) -> bool:
    """The triple lock. True only if all three conditions hold; prints why not otherwise."""
    if robot_flag != "go2":
        print("not arming: --robot is not 'go2'")
        return False
    if os.environ.get("GO2_ARMED") != "1":
        print("not arming: set GO2_ARMED=1 in this shell first (export GO2_ARMED=1)")
        return False
    print("\n=== ACTIVE SAFETY LIMITS (configs/safety.yaml) ===")
    print(
        f"  vx <= {limits.vx_max} m/s   vy <= {limits.vy_max} m/s   vyaw <= {limits.vyaw_max} rad/s"
    )
    print(
        f"  watchdog {limits.watchdog_s} s   min distance {limits.min_distance_m} m   "
        f"lost target stop {limits.lost_target_stop_s} s"
    )
    print("  Kill switch holder ready? Area clear? Robot on stand (V2) or floor (V3)?")
    if ask("Type ARM to allow motion commands: ").strip() != "ARM":
        print("not armed")
        return False
    print("ARMED")
    return True


class Go2CameraSource:
    """Go2 front camera (gate V1). read() -> Frame with time.monotonic() timestamps."""

    def __init__(self, interface: str, timeout_s: float = 3.0) -> None:
        init_dds(interface)
        from unitree_sdk2py.go2.video.video_client import VideoClient

        self.client = VideoClient()
        self.client.SetTimeout(timeout_s)
        self.client.Init()

    def read(self) -> Frame | None:
        code, data = self.client.GetImageSample()
        t = time.monotonic()
        if code != 0:
            log.warning("GetImageSample code %s", code)
            return None
        img = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
        return None if img is None else Frame(img, t)

    def close(self) -> None:
        pass


# What the fist gesture ("sit") does on the real robot: "lie_down" (StandDown) or "sit"
# (Unitree's dog sit). Lie down chosen on 2026-12-18: when sitting the head tilts up and the
# camera lost the hands, so thumb-up to stand was not seen; lying down also saves battery.
REST_POSE = "lie_down"

# Tricks the real robot may do when safety.yaml tricks_on_real_robot is true. Owner choice
# 2026-12-18: heart and hello (wave). Dance1 moves a lot more: off until tried with a mentor.
REAL_TRICKS = {"heart", "hello"}


class Go2Robot:
    """Robot backend for the real Go2 (gates V2/V3). Implements the Robot protocol.

    Only constructed after arm_go2() returned True. Every call is logged. On exit (normal,
    exception or Ctrl+C) StopMove() is sent once more.
    """

    def __init__(
        self, interface: str, armed: bool, dry_run: bool = False, tricks_allowed: bool = False
    ) -> None:
        if not armed and not dry_run:
            raise PermissionError("Go2Robot needs arm_go2() == True (or --dry-run)")
        self.dry_run = dry_run
        self.tricks_allowed = tricks_allowed  # safety.yaml tricks_on_real_robot (after V3)
        self._resting: str | None = None  # None = standing, else REST_POSE
        if interface.startswith("relay:"):  # over Wi-Fi via the Jetson (tools/jetson/command_relay.py)
            from companion.io.relay_client import RelayClient, parse_relay

            self.client = RelayClient(*parse_relay(interface))
            atexit.register(self.stop)
            log.warning("Go2Robot ready via relay (%s)", "DRY RUN: no motion" if dry_run else "ARMED")
            return
        init_dds(interface)
        from unitree_sdk2py.go2.sport.sport_client import SportClient

        self.client = SportClient()
        self.client.SetTimeout(10.0)
        self.client.Init()
        atexit.register(self.stop)
        log.warning("Go2Robot ready (%s)", "DRY RUN: no motion" if dry_run else "ARMED")

    def _call(self, name: str, *args) -> None:
        log.info("Go2 %s%s%s", name, args, " [dry-run]" if self.dry_run else "")
        if not self.dry_run:
            getattr(self.client, name)(*args)

    def send(self, cmd: VelocityCmd) -> None:
        self._call("Move", float(cmd.vx), float(cmd.vy), float(cmd.vyaw))

    def stop(self) -> None:
        self._call("StopMove")

    def stand(self) -> None:
        if self._resting == "sit":
            self._call("RiseSit")  # from a dog sit
        else:
            self._call("StandUp")  # from lying down (or already standing: harmless)
        self._call("BalanceStand")
        self._resting = None

    def sit(self) -> None:
        """The fist gesture. REST_POSE decides: lie down (default) or a dog sit."""
        self._call("StopMove")
        if REST_POSE == "sit":
            self._call("Sit")  # sports-mode dog sit: the head tilts up, the camera loses hands
        else:
            self._call("StandDown")  # lie down: saves battery, stands up again with StandUp
        self._resting = REST_POSE

    def trick(self, name: str) -> None:
        """Unitree's built-in Heart / Dance1 / Hello, only if safety.yaml allows robot tricks."""
        if not self.tricks_allowed:
            log.warning("trick %s refused: tricks_on_real_robot is false (safety.yaml)", name)
            return
        if name not in REAL_TRICKS:
            log.warning("trick %s refused: not in REAL_TRICKS (only %s on the real robot)",
                        name, sorted(REAL_TRICKS))
            return
        self._call("StopMove")
        self._call({"heart": "Heart", "dance": "Dance1", "hello": "Hello"}[name])


class Go2StateRecorder:
    """Records SportModeState and LiDAR clouds (gate V1, read-only) to .npz files."""

    def __init__(self, interface: str, lidar_topic: str = "rt/utlidar/cloud") -> None:
        init_dds(interface)
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        self.states: list[tuple[float, list[float]]] = []
        self.clouds: list[tuple[float, np.ndarray]] = []
        self._state_sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self._state_sub.Init(self._on_state, 10)
        self._lidar_sub = ChannelSubscriber(lidar_topic, PointCloud2_)
        self._lidar_sub.Init(self._on_cloud, 10)

    def _on_state(self, msg) -> None:
        self.states.append(
            (time.monotonic(), [*msg.position, *msg.velocity, msg.yaw_speed, *msg.imu_state.rpy])
        )

    def _on_cloud(self, msg) -> None:
        self.clouds.append((time.monotonic(), pointcloud2_xyz(msg)))

    def save(self, folder) -> None:
        import pathlib

        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.states:
            t, s = zip(*self.states, strict=True)
            np.savez(folder / "state.npz", t=np.array(t), state=np.array(s))
        for i, (t, pts) in enumerate(self.clouds):
            np.savez_compressed(folder / f"cloud_{i:05d}.npz", t=t, xyz=pts)
        log.info("saved %d states, %d clouds to %s", len(self.states), len(self.clouds), folder)


def pointcloud2_xyz(msg) -> np.ndarray:
    """N x 3 float32 from a sensor_msgs/PointCloud2 with float32 x, y, z fields."""
    offsets = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    n = len(raw) // step
    rows = raw[: n * step].reshape(n, step)
    cols = [rows[:, offsets[k] : offsets[k] + 4].copy().view(np.float32)[:, 0] for k in "xyz"]
    pts = np.stack(cols, axis=1)
    return pts[np.isfinite(pts).all(axis=1)]
