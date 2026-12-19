"""Can the Go2's own L1 LiDAR see behind the robot? (read-only, offline)

Record twice with the robot standing still (apps/record_go2.py, nothing is sent):
  1. nothing behind the robot           -> data/recordings/<A>
  2. a box or chair ~1 m behind it      -> data/recordings/<B>
Then:
    python apps/lidar_check.py --empty data/recordings/<A> --with data/recordings/<B>

It finds the points that are only in recording 2 (the box) and says where they are,
in two readings of the cloud: "odom" (the cloud is in the robot's world frame; the robot
pose from state.npz is taken out) and "sensor" (the cloud is in the LiDAR's own frame).
The reading that puts the box ~1 m behind (bearing near 180 deg) is the right one.

With only --empty it prints how many points each 30-degree sector around the robot has.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

VOXEL = 0.1  # m
BAND = (-0.25, 0.6)  # height band around the body centre that counts as obstacle [m]


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, float]:
    files = sorted(glob.glob(str(folder / "cloud_*.npz")))
    if not files:
        raise SystemExit(f"no cloud_*.npz in {folder}")
    pts = np.concatenate([np.load(f)["xyz"] for f in files])
    st = np.load(folder / "state.npz")["state"]
    return pts, st[:, :3].mean(0), float(np.median(st[:, 9]))


def to_robot(pts: np.ndarray, pos: np.ndarray, yaw: float) -> np.ndarray:
    rel = pts - pos
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.c_[c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1], rel[:, 2]]


def sectors(xyz: np.ndarray) -> dict[str, int]:
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    m = (r > 0.5) & (r < 5) & (xyz[:, 2] > BAND[0]) & (xyz[:, 2] < BAND[1])
    ang = np.degrees(np.arctan2(xyz[m, 1], xyz[m, 0]))
    h, _ = np.histogram(ang, np.arange(-180, 181, 30))
    return {f"{a}..{a + 30}": int(n) for a, n in zip(range(-180, 180, 30), h, strict=True)}


def new_points(empty: np.ndarray, with_: np.ndarray) -> np.ndarray:
    seen = {tuple(v) for v in np.floor(empty / VOXEL).astype(int)}
    keys = np.floor(with_ / VOXEL).astype(int)
    keep = np.array([tuple(k) not in seen for k in keys])
    return with_[keep]


def describe(name: str, xyz: np.ndarray) -> str:
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    m = (r > 0.4) & (r < 3) & (xyz[:, 2] > BAND[0]) & (xyz[:, 2] < BAND[1])
    if m.sum() < 20:
        return f"{name:7s}: too few new points ({int(m.sum())})"
    ang = np.degrees(np.arctan2(xyz[m, 1], xyz[m, 0]))
    h, edges = np.histogram(ang, np.arange(-180, 181, 30))
    i = int(h.argmax())
    sel = (ang >= edges[i]) & (ang < edges[i + 1])
    return (f"{name:7s}: most new points at bearing {edges[i]:.0f}..{edges[i + 1]:.0f} deg, "
            f"{np.median(r[m][sel]):.2f} m away ({int(sel.sum())} points; 0 = front, 180 = behind)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--empty", type=Path, required=True)
    ap.add_argument("--with", dest="with_", type=Path)
    a = ap.parse_args()
    e_pts, e_pos, e_yaw = load(a.empty)
    if a.with_ is None:
        print("points per sector (odom reading; 0 = front, +-180 = behind, + = left):")
        for k, v in sectors(to_robot(e_pts, e_pos, e_yaw)).items():
            print(f"  {k:>10s} deg: {v}")
        return
    w_pts, w_pos, w_yaw = load(a.with_)
    print(describe("odom", to_robot(new_points(e_pts, w_pts), w_pos, w_yaw)))
    print(describe("sensor", new_points(e_pts, w_pts)))
    print("The reading that says ~180 deg and ~1 m is the right frame for the robot code.")


if __name__ == "__main__":
    main()
