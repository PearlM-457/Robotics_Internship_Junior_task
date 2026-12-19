"""Run the sim2real L1 test (38 s) on our 3D walker and compare with Part B run B.

Same timetable as kit/autopilot.py (t = 0 when the policy starts), same metric as
go2-sim2real/02-experiment-protocol.md 4.2: mean measured body-frame vx / yaw rate per
segment, after a 1 s settle window. Reference: report 05 § 2.2 (run B, unitree_mujoco +
rl_real_go2, mean of 3 runs).

    python apps/walker_check.py
"""

from __future__ import annotations

import argparse

import numpy as np

from companion.config import load_all
from companion.interfaces import VelocityCmd
from companion.sim.mujoco_go2.world3d import World3D
from companion.sim.scenarios import make_scenario

# (start s, end s, name, vx, vyaw) from kit/autopilot.py L1; stops in between are 0
L1 = [(3.0, 7.0, "forward", 0.3, 0.0), (10.0, 14.0, "backward", -0.3, 0.0),
      (17.0, 21.0, "turn left (spot)", 0.0, 0.5), (24.0, 28.0, "turn right (spot)", 0.0, -0.5),
      (31.0, 35.0, "arc", 0.2, 0.3)]  # fmt: skip
END = 38.0
SETTLE = 1.0
RUN_B = {"forward": (0.228, None), "backward": (-0.213, None), "turn left (spot)": (None, 0.021),
         "turn right (spot)": (None, -0.076), "arc": (0.156, 0.123)}  # fmt: skip


def command_at(t: float) -> tuple[float, float]:
    for t0, t1, _, vx, vyaw in L1:
        if t0 <= t < t1:
            return vx, vyaw
    return 0.0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--delay", type=float, default=0.0, help="command delay [s] (rl_sar: ~0)")
    args = ap.parse_args()
    cfg = load_all()
    sim = cfg.default.sim.__class__(**{**cfg.default.sim.__dict__, "cmd_delay_s": args.delay})
    w = World3D(make_scenario("straight", 0.35), sim, cfg.default.camera.hfov_go2_deg)
    t0 = w.t
    log = []
    while w.t - t0 < END:
        t = w.t - t0
        vx, vyaw = command_at(t)
        w.set_command(VelocityCmd(vx, 0.0, vyaw, w.t))
        w.step()
        log.append((t, *w.vel))
    a = np.array(log)
    print(f"{'segment':20s} {'command':>14s} {'ours':>16s} {'Part B run B':>16s}")
    for s, e, name, vx, vyaw in L1:
        seg = a[(a[:, 0] >= s + SETTLE) & (a[:, 0] < e)]
        mvx, myaw = seg[:, 1].mean(), seg[:, 3].mean()
        ref_vx, ref_yaw = RUN_B[name]
        if vx != 0.0:
            print(
                f"{name:20s} {f'vx {vx:+.2f}':>14s} {f'{mvx:+.3f} ({100 * mvx / vx:3.0f} %)':>16s}"
                f" {f'{ref_vx:+.3f} ({100 * ref_vx / vx:3.0f} %)':>16s}"
            )
        if vyaw != 0.0:
            print(
                f"{'' if vx else name:20s} {f'yaw {vyaw:+.2f}':>14s} "
                f"{f'{myaw:+.3f} ({100 * myaw / vyaw:3.0f} %)':>16s}"
                f" {f'{ref_yaw:+.3f} ({100 * ref_yaw / vyaw:3.0f} %)':>16s}"
            )
    print(f"fallen: {w.fallen}")


if __name__ == "__main__":
    main()
