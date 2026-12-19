"""Run a scenario in the 2D sim, live or headless.

Examples:
    python apps/run_sim2d.py --scenario straight --mode behind
    python apps/run_sim2d.py --scenario turn90 --mode side_left --start in_position
    python apps/run_sim2d.py --scenario crossing --controller keyboard
    python apps/run_sim2d.py --scenario straight --mode diagonal --headless --record auto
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
from companion.sim.runner import SimRunner, still_controller
from companion.sim.scenarios import SCENARIOS, make_scenario, start_in_position

MODES = ["track", "behind", "diagonal", "diagonal_left", "side_left", "side_right"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="straight")
    ap.add_argument(
        "--controller",
        choices=["follow", "keyboard", "still"],
        default="follow",
        help="follow = our follow controller; keyboard = drive it yourself",
    )
    ap.add_argument(
        "--mode", choices=MODES, default="behind", help="follow mode (keys 1-5 switch live)"
    )
    ap.add_argument(
        "--start",
        choices=["behind", "in_position"],
        default="behind",
        help="behind: start 1.5 m behind the person; in_position: start at the mode's spot",
    )
    ap.add_argument("--config", type=Path, default=None, help="configs folder (default: configs/)")
    ap.add_argument(
        "--headless", action="store_true", help="no window; run to the end, print a summary"
    )
    ap.add_argument(
        "--record",
        default=None,
        help="save the run: a folder path, or 'auto' for experiments/<date>_<scenario>_<mode>",
    )
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--seed", type=int, default=0, help="random seed for camera noise")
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


def build(args, cfg):
    start = None
    if args.start == "in_position":
        off = cfg.modes.modes[args.mode]
        start = start_in_position(
            args.mode, off.dx, off.dy, math.radians(cfg.modes.controller.keep_in_view_deg)
        )
    scenario = make_scenario(args.scenario, cfg.default.sim.person_speed, robot_start=start)
    if args.controller == "follow":
        controller = FollowController(cfg.modes, args.mode)
    elif args.controller == "still":
        controller = still_controller
    else:
        from companion.sim.view2d import KeyboardController

        controller = KeyboardController()
    return SimRunner(scenario, cfg, controller, seed=args.seed, lidar=args.lidar)


def record(args, cfg, runner: SimRunner) -> None:
    if not args.record:
        return
    folder = Path(args.record)
    if args.record == "auto":
        folder = Path("experiments") / f"{dt.date.today()}_{args.scenario}_{args.mode}"
    off = cfg.modes.modes[args.mode]
    meta = {
        "scenario": args.scenario, "mode": args.mode, "controller": args.controller,
        "start": args.start, "seed": args.seed, "dx": off.dx, "dy": off.dy,
        "translate": off.translate, "min_distance_m": cfg.safety.min_distance_m,
    }  # fmt: skip
    save_run(folder, runner.log, meta, args.config)
    print(f"saved -> {folder}   (next: python apps/evaluate.py {folder})")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_all(args.config)

    if args.headless:
        if args.controller == "keyboard":
            raise SystemExit("--headless can't use the keyboard; use --controller follow or still")
        runner = build(args, cfg)
        print(runner.run())
        record(args, cfg, runner)
        return

    import pygame

    from companion.sim.view2d import View2D

    view = View2D()
    runner = build(args, cfg)
    mode_keys = {getattr(pygame, f"K_{i + 1}"): m for i, m in enumerate(MODES)}
    paused, running = False, True
    wall_start, sim_start = time.perf_counter(), 0.0

    while running and not runner.done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    runner.safe.kill()
                elif event.key == pygame.K_r:
                    runner.safe.reset()
                elif event.key == pygame.K_p:
                    paused = not paused
                    wall_start, sim_start = time.perf_counter(), runner.world.t
                elif event.key in mode_keys and isinstance(runner.controller, FollowController):
                    args.mode = mode_keys[event.key]
                    runner.controller.set_mode(args.mode)

        if not paused:
            target_t = sim_start + (time.perf_counter() - wall_start) * args.speed
            while runner.world.t < target_t and not runner.done:
                runner.step()
        view.draw(runner, args.mode, cfg.modes.modes[args.mode], paused)
        time.sleep(0.01)

    print(runner.summary())
    view.close()
    record(args, cfg, runner)


if __name__ == "__main__":
    main()
