"""Run a scenario with the 3D Go2 in MuJoCo (himloco walker), live or headless.

First time only:  python apps/setup_go2_sim.py
Examples:
    python apps/run_sim3d.py --scenario straight --mode behind
    python apps/run_sim3d.py --scenario crossing --mode diagonal --camera
    python apps/run_sim3d.py --scenario turn90 --mode behind --headless --record auto

In the viewer: keys 1-5 switch mode (track, behind, diagonal, side_left, side_right),
SPACE = kill, R = reset kill. Mouse: drag to rotate, scroll to zoom.
(Click inside the 3D window first so it gets the keys.)
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import math
import time
from pathlib import Path

from companion.config import load_all
from companion.control.follow_controller import FollowController
from companion.eval.logger import save_run
from companion.sim.mujoco_go2.world3d import World3D
from companion.sim.runner import SimRunner, still_controller
from companion.sim.scenarios import SCENARIOS, make_scenario, start_in_position

MODES = ["track", "behind", "diagonal", "diagonal_left", "side_left", "side_right"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="straight")
    ap.add_argument("--mode", choices=MODES, default="behind")
    ap.add_argument("--controller", choices=["follow", "still"], default="follow")
    ap.add_argument("--start", choices=["behind", "in_position"], default="in_position")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--headless", action="store_true", help="no window; print a summary")
    ap.add_argument("--camera", action="store_true", help="also show the Go2 head camera")
    ap.add_argument(
        "--record", default=None, help="folder, or 'auto' for experiments/<date>_3d_..."
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--lidar",
        nargs="?",
        const="config",
        default=None,
        choices=["config", "2d", "3d"],
        help="give the sim dog a LiDAR: --lidar = the kind in default.yaml; --lidar 2d = a flat "
        "scanner on top (like the lab's); --lidar 3d = Unitree's L1",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_all(args.config)
    start = None
    if args.start == "in_position":
        off = cfg.modes.modes[args.mode]
        k = math.radians(cfg.modes.controller.keep_in_view_deg)
        start = start_in_position(args.mode, off.dx, off.dy, k)
    scenario = make_scenario(args.scenario, cfg.default.sim.person_speed, robot_start=start)
    world = World3D(scenario, cfg.default.sim, cfg.default.camera.hfov_go2_deg, args.seed)
    controller = (
        FollowController(cfg.modes, args.mode) if args.controller == "follow" else still_controller
    )
    runner = SimRunner(scenario, cfg, controller, seed=args.seed, world=world, lidar=args.lidar)

    if args.headless:
        print(runner.run(), "| fallen" if world.fallen else "")
    else:
        live(runner, world, args)
        print(runner.summary())
    world.close()

    if args.record:
        folder = Path(args.record)
        if args.record == "auto":
            folder = Path("experiments") / f"{dt.date.today()}_3d_{args.scenario}_{args.mode}"
        off = cfg.modes.modes[args.mode]
        meta = {
            "scenario": args.scenario, "mode": args.mode, "robot": "mujoco_himloco",
            "start": args.start, "seed": args.seed, "dx": off.dx, "dy": off.dy,
            "translate": off.translate, "min_distance_m": cfg.safety.min_distance_m,
        }  # fmt: skip
        save_run(folder, runner.log, meta, args.config)
        print(f"saved -> {folder}   (next: python apps/evaluate.py {folder})")


def live(runner: SimRunner, world: World3D, args) -> None:
    import mujoco
    import mujoco.viewer

    keys = {ord(str(i + 1)): m for i, m in enumerate(MODES)}

    def on_key(code: int) -> None:
        if code in keys and isinstance(runner.controller, FollowController):
            runner.controller.set_mode(keys[code])
            print(f"mode -> {keys[code]}")
        elif code == 32:  # space
            runner.safe.kill()
            print("KILL (press R to reset)")
        elif code == ord("R"):
            runner.safe.reset()
            print("reset")

    cv2 = None
    if args.camera:
        import cv2

    with mujoco.viewer.launch_passive(world.model, world.data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = world.model.body("base_link").id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 4.0, -25.0, 180.0
        wall0, sim0 = time.perf_counter(), world.t
        frame = 0
        while viewer.is_running() and not runner.done:
            target = sim0 + (time.perf_counter() - wall0)
            while world.t < target and not runner.done:
                runner.step()
            viewer.sync()
            frame += 1
            if cv2 is not None and frame % 3 == 0:
                img = world.render_head(480, 360)[:, :, ::-1].copy()
                log = runner.last_log
                status = "BLOCKED: " + log.stop_reason if log and log.sent is None else "ok"
                cv2.putText(
                    img,
                    f"{runner.controller.mode if args.controller == 'follow' else ''}  {status}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    2,
                )
                cv2.imshow("Go2 head camera", img)
                cv2.waitKey(1)
            time.sleep(0.005)
    if cv2 is not None:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
