"""Before robot day: check the robot computer WITHOUT connecting to the robot.

Run in .venv-wsl (or on the lab Ubuntu machine), in this folder:
    python apps/check_robot_setup.py

Checks: Python version, cyclonedds, unitree_sdk2_python and the exact functions/fields
our code uses, our own package, the YOLO model, onnxruntime, OpenCV, the safety limits,
and the arming lock. Sends nothing anywhere.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ok_all = True


def check(name: str, fn) -> None:
    global ok_all
    try:
        info = fn()
        print(f"  ok    {name}{'  (' + str(info) + ')' if info else ''}")
    except Exception as e:  # noqa: BLE001 - report everything, keep going
        ok_all = False
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")


def python_version():
    v = sys.version_info
    assert (3, 10) <= (v.major, v.minor) <= (3, 12), "cyclonedds 0.10.2 needs Python 3.10-3.12"
    return f"{v.major}.{v.minor}.{v.micro}"


def cyclonedds():
    import cyclonedds

    return getattr(cyclonedds, "__version__", "installed")


def sdk_api():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # noqa: F401
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.go2.video.video_client import VideoClient

    for cls, names in ((SportClient, ["Init", "SetTimeout", "Move", "StopMove", "StandUp",
                                      "StandDown", "BalanceStand", "Sit", "RiseSit", "Heart",
                                      "Hello", "Dance1"]),
                       (VideoClient, ["Init", "SetTimeout", "GetImageSample"])):  # fmt: skip
        missing = [n for n in names if not hasattr(cls, n)]
        assert not missing, f"{cls.__name__} lacks {missing}"
    return "SportClient + VideoClient functions present"


def sdk_messages():
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    for cls, fields in ((SportModeState_, ["position", "velocity", "yaw_speed", "imu_state"]),
                        (PointCloud2_, ["fields", "point_step", "data"])):  # fmt: skip
        have = getattr(cls, "__annotations__", {})
        missing = [f for f in fields if f not in have]
        assert not missing, f"{cls.__name__} lacks {missing}"
    return "SportModeState_ + PointCloud2_ fields present"


def our_code():
    import companion.io.go2  # noqa: F401
    import companion.pipeline  # noqa: F401

    return "companion imports"


def model():
    p = Path(__file__).resolve().parents[1] / "data" / "models" / "yolo11n-pose.onnx"
    assert p.is_file(), f"{p} missing (copy data/models from Windows, same folder)"
    import onnxruntime  # noqa: F401

    return f"{p.stat().st_size // 1_000_000} MB, onnxruntime {onnxruntime.__version__}"


def opencv():
    import cv2

    return cv2.__version__


def limits():
    from companion.config import load_all

    s = load_all().safety
    return f"vx {s.vx_max}, vy {s.vy_max}, total {s.v_total_max} m/s, vyaw {s.vyaw_max} rad/s"


def arming():
    return (
        "GO2_ARMED=1 is SET - only for V2/V3!"
        if os.environ.get("GO2_ARMED") == "1"
        else "GO2_ARMED not set (good for V1)"
    )


if __name__ == "__main__":
    print("Robot computer check (no robot connection):")
    steps = [("Python 3.10-3.12", python_version), ("cyclonedds", cyclonedds),
             ("unitree_sdk2py functions", sdk_api), ("unitree_sdk2py messages", sdk_messages),
             ("our package", our_code), ("YOLO model", model), ("OpenCV", opencv),
             ("safety limits", limits), ("arming lock", arming)]  # fmt: skip
    for name, fn in steps:
        check(name, fn)
    print(
        "\nALL GOOD - next: docs/robot-day.md, network steps"
        if ok_all
        else "\nfix the FAIL lines first (docs/robot-day.md has the setup)"
    )
