"""One check before booking a robot slot: is the LAPTOP side ready? (stage V0, no robot)

Run in PowerShell with .venv-win active, in the project folder:
    python apps/preflight.py              # everything, including the webcam
    python apps/preflight.py --no-camera  # skip the webcam (e.g. it's in use)

Checks: Python and the virtual environment, our package, the config files (and the
safety limits in them), the models, MediaPipe / onnxruntime / OpenCV / pygame, the 3D
sim files, the webcam, and finally the whole test suite. Sends nothing anywhere.
Ends with ALL GOOD, or a list of what to fix. The robot computer has its own check:
apps/check_robot_setup.py (in WSL / on the lab Ubuntu machine).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YOLO_SHA256 = "978822b83eeba27b2087031d3f1b9ff8cb98ef0ca4a474fe51d7e2bf1ae28b71"
results: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        info = fn()
        results.append((name, True, str(info or "")))
        print(f"  ok    {name}{'  (' + str(info) + ')' if info else ''}")
    except Exception as e:  # noqa: BLE001 - report everything, keep going
        results.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")


def python_env():
    v = sys.version_info
    assert (3, 11) <= (v.major, v.minor) <= (3, 12), (
        f"need Python 3.11/3.12, got {v.major}.{v.minor}"
    )
    venv = os.environ.get("VIRTUAL_ENV") or (sys.prefix if sys.prefix != sys.base_prefix else "")
    assert venv, "no virtual environment active: run .\\.venv-win\\Scripts\\Activate.ps1 first"
    return f"Python {v.major}.{v.minor}.{v.micro}, venv {Path(venv).name}"


def package():
    import companion

    return Path(companion.__file__).parent.relative_to(ROOT)


def configs():
    from companion.config import load_all

    cfg = load_all()
    s = cfg.safety
    return (
        f"speed <= {s.v_total_max} m/s, stop closer than {s.min_distance_m} m, "
        f"tricks on robot: {'ON' if s.tricks_on_real_robot else 'off'}, "
        f"lidar {cfg.default.lidar.kind}"
    )


def models():
    from companion.config import load_all

    d = load_all().default.models
    yolo, gest = ROOT / d.person_pose, ROOT / d.gesture
    assert yolo.is_file(), f"{yolo.name} missing: python apps/setup_models.py"
    assert gest.is_file(), f"{gest.name} missing: python apps/setup_models.py"
    same = hashlib.sha256(yolo.read_bytes()).hexdigest() == YOLO_SHA256
    assert same, f"{yolo.name} differs from the tested one: python apps/setup_models.py"
    return f"{yolo.name}, {gest.name}"


def libraries():
    import cv2
    import mediapipe
    import onnxruntime
    import pygame  # noqa: F401

    return (
        f"OpenCV {cv2.__version__}, MediaPipe {mediapipe.__version__}, "
        f"onnxruntime {onnxruntime.__version__}"
    )


def sim3d():
    from companion.sim.mujoco_go2.assets import is_ready

    assert is_ready(), "3D Go2 files missing: python apps/setup_go2_sim.py"
    import mujoco

    return f"MuJoCo {mujoco.__version__}"


def webcam():
    import cv2

    from companion.config import load_all

    idx = load_all().default.camera.webcam_index
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(idx, backend)
    try:
        ok, img = cap.read()
        assert ok and img is not None, f"camera {idx} gave no picture (python apps/list_cameras.py)"
        assert img.mean() > 10, (
            f"camera {idx} picture is black: wrong camera? (apps/list_cameras.py)"
        )
        return f"camera {idx}, {img.shape[1]}x{img.shape[0]}"
    finally:
        cap.release()


def tests():
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    assert r.returncode == 0, f"{last}  (run `python -m pytest -q` to see which)"
    return last


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--no-camera", action="store_true", help="skip the webcam check")
    args = ap.parse_args()
    print("Laptop check before robot day (no robot connection):")
    steps = [("Python + virtual environment", python_env), ("our package", package),
             ("config files + safety limits", configs), ("models", models),
             ("libraries", libraries), ("3D Go2 sim", sim3d)]  # fmt: skip
    if not args.no_camera:
        steps.append(("webcam", webcam))
    steps.append(("all tests (takes ~1 min)", tests))
    for name, fn in steps:
        check(name, fn)
    failed = [n for n, ok, _ in results if not ok]
    if failed:
        print(f"\nfix these first: {', '.join(failed)}")
        sys.exit(1)
    print("\nALL GOOD - laptop side ready. Next: robot computer (apps/check_robot_setup.py in WSL)")


if __name__ == "__main__":
    main()
