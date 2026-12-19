"""The full chain live: webcam/video -> perception + gestures -> behaviour -> controller
-> SafeMove -> robot.

    python apps/run_pipeline.py --source webcam --robot sim2d                # the demo
    python apps/run_pipeline.py --source webcam --robot mock                 # print commands
    python apps/run_pipeline.py --source webcam --robot sim2d --record experiments/demo1
    python apps/run_pipeline.py --source video:data/clips/walk.mp4 --robot sim2d --headless

--robot sim2d: the laptop camera puts YOU into the 2D world; the sim dog follows you.
--dog-start 1.5: the sim dog starts 1.5 m behind the laptop, so you can sit at your desk.
--robot sim3d: same, but the dog is the MuJoCo Go2 (3D window opens too). Needs
               `python apps/setup_go2_sim.py` once. Sit and tricks only show as text there:
               the walking policy can't sit or dance.

REAL ROBOT (gates V1-V3, docs/robot-day.md; .venv-wsl or lab Ubuntu only):
    python apps/run_pipeline.py --source go2 --robot mock --interface eth0           # V1
    python apps/run_pipeline.py --source go2 --robot go2 --interface eth0 --dry-run  # prints only
    GO2_ARMED=1 python apps/run_pipeline.py --source go2 --robot go2 --interface eth0  # V2/V3
--robot go2 asks you to type ARM after printing the active speed limits.
Start: show index finger up (lock) then thumb up (follow), or press L then F.
Keys: SPACE stop, F follow, L lock, U unlock, S sit, T stand, N next mode, 1-5 mode,
K kill switch, R reset kill, Q / ESC quit.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from companion.behaviour.state_machine import KEYBOARD, Behaviour
from companion.config import load_all
from companion.control.follow_controller import FollowController
from companion.control.safe_move import SafeMove
from companion.io.recorder import EventLog, RecordingSource
from companion.io.robots import MockRobot
from companion.io.sources import open_source
from companion.perception.detector import PoseDetector
from companion.pipeline import (
    BehaviourController,
    LatencyLog,
    LivePerson,
    LiveWorld,
    Perception,
    PerceptionThread,
    camera_to_world,
    make_live_world3d,
)
from companion.sim.geometry import Pose2D
from companion.sim.runner import SimRunner

MODES = ["track", "behind", "diagonal", "diagonal_left", "side_left", "side_right", "gestures_only"]


LIDAR_ONLY_MAX_S = 2.0  # follow on LiDAR alone (camera lost you) for at most this long [s]


def free_folder(folder: Path) -> Path:
    """--record into a folder that already has a run would overwrite it: use name_2, _3 ..."""
    folder = Path(folder)
    if not folder.exists() or not any(folder.iterdir()):
        return folder
    n = 2
    while (folder.parent / f"{folder.name}_{n}").exists():
        n += 1
    new = folder.parent / f"{folder.name}_{n}"
    print(f"{folder} already has a run: recording to {new} instead")
    return new


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--source",
        default="webcam",
        help="webcam | webcam:<n> (another camera, e.g. RealSense) | video:<path> | go2 (V1)\n"
        "| net:<port> (a Windows camera sent to WSL by apps/camera_bridge.py)",
    )
    ap.add_argument(
        "--camera-name",
        default=None,
        help="which distance calibration to use (configs/calibration.yaml), e.g. webcam:3\n"
        "for a RealSense sent with net:<port>. Default: from --source",
    )
    ap.add_argument(
        "--robot",
        choices=["mock", "sim2d", "sim3d", "go2"],
        default="sim2d",
        help="go2 = REAL ROBOT, gate V2+ (triple lock, docs/robot-day.md)",
    )
    ap.add_argument(
        "--interface",
        default=None,
        help="network interface to the Go2 (go2 only), or relay:<jetson-ip> to send the\n"
        "commands over Wi-Fi through tools/jetson/command_relay.py",
    )
    ap.add_argument("--dry-run", action="store_true", help="go2: connect and print, never move")
    ap.add_argument(
        "--mode",
        choices=MODES,
        default="behind",
        help="start mode; gestures_only = keep the default, change only by gesture",
    )
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--record", type=Path, default=None, help="save frames + events here")
    ap.add_argument("--headless", action="store_true", help="no window (video sources)")
    ap.add_argument("--no-gestures", action="store_true", help="skip MediaPipe (keys only)")
    ap.add_argument(
        "--max-speed",
        type=float,
        default=None,
        metavar="M_S",
        help="lower the walking speed limit for this run (e.g. 0.15 for the first real steps); "
        "can only lower configs/safety.yaml, never raise it",
    )
    ap.add_argument(
        "--dog-start",
        type=float,
        default=0.0,
        metavar="M",
        help="sim2d/sim3d: the sim dog starts M metres behind the laptop camera "
        "(e.g. 1.5 to test sitting at your desk)",
    )
    ap.add_argument(
        "--lidar",
        nargs="?",
        const="config",
        default=None,
        choices=["config", "2d", "3d"],
        help="give the sim dog a LiDAR: --lidar = the kind in default.yaml; --lidar 2d = a flat "
        "scanner on top (like the lab's); --lidar 3d = Unitree's L1",
    )
    ap.add_argument(
        "--lidar-net",
        default=None,
        metavar="JETSON_IP[:PORT]",
        help="real robot: use the Go2's own L1 LiDAR, sent by tools/jetson/lidar_sender.py.\n"
        "Camera + LiDAR fusion: the camera says WHO, the LiDAR says WHERE. Back-up stays off\n"
        "(the L1 can't see behind the robot).",
    )
    return ap.parse_args()


def slower(cfg, max_speed: float | None):
    """--max-speed: LOWER the walking limits for this run (never raises them)."""
    if max_speed is None:
        return cfg
    if max_speed <= 0:
        raise SystemExit("--max-speed must be > 0")
    s = cfg.safety
    lim = {k: min(getattr(s, k), max_speed) for k in ("vx_max", "vy_max", "v_total_max",
                                                      "back_off_max")}  # fmt: skip
    print(f"--max-speed {max_speed}: walking limited to {lim['v_total_max']} m/s this run")
    return replace(cfg, safety=replace(s, **lim))


def build(args):
    cfg = slower(load_all(args.config), args.max_speed)
    d = cfg.default
    source = open_source(
        args.source, d.camera.width, d.camera.height, d.camera.webcam_index, args.interface
    )
    if args.record:
        args.record = free_folder(args.record)
        source = RecordingSource(source, args.record)
    recognizer = None
    if not args.no_gestures:
        try:
            from companion.gestures.recognizer import GestureRecognizer

            recognizer = GestureRecognizer(Path(d.models.gesture))
        except (FileNotFoundError, ImportError) as e:
            print(f"gestures off ({e}); keyboard still works")
    detector = PoseDetector(Path(d.models.person_pose), d.perception.conf, d.perception.iou)
    # distance calibration entry (configs/calibration.yaml): "webcam", "webcam:2", "go2"
    camera = args.camera_name or (
        args.source if args.source in ("go2",) or args.source.startswith("webcam:") else "webcam"
    )
    perception = Perception(cfg, detector, recognizer, camera, args.config)
    behaviour = Behaviour(
        cfg.modes.default_mode,
        cfg.safety.lost_target_stop_s,
        cfg.modes.controller.search_max_s,
        cfg.safety.tricks_min_distance_m,
        cfg.modes.controller.back_up_max_m / cfg.modes.controller.back_off_speed,
    )
    if args.mode != "gestures_only":
        behaviour.mode = args.mode
    ctrl = BehaviourController(behaviour, FollowController(cfg.modes, behaviour.mode))
    return cfg, source, perception, behaviour, ctrl


def apply(out, perception, robot) -> None:
    if out is None:
        return
    if out.request_lock:
        perception.request_lock()
    if out.request_unlock:
        perception.request_unlock()
    if out.action == "sit":
        robot.sit()
    elif out.action == "stand":
        robot.stand()
    elif out.action in ("heart", "dance", "hello"):
        robot.trick(out.action)
    elif out.action == "photo":
        perception.request_photo()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg, source, perception, behaviour, ctrl = build(args)
    thread = PerceptionThread(source, perception)
    events = EventLog(args.record / "events.jsonl") if args.record else None
    latency = LatencyLog()
    live = args.source in ("webcam", "go2") or args.source.startswith(("webcam:", "net:"))

    if args.robot == "go2":  # THE TRIPLE LOCK (CLAUDE.md §2)
        from companion.io.go2 import Go2Robot, arm_go2

        if not args.interface:
            raise SystemExit("--robot go2 needs --interface")
        armed = False if args.dry_run else arm_go2(args.robot, cfg.safety)
        if not armed and not args.dry_run:
            raise SystemExit("not armed: nothing was sent to the robot")
        person, world, runner = None, None, None
        robot = Go2Robot(
            args.interface,
            armed=armed,
            dry_run=args.dry_run,
            tricks_allowed=cfg.safety.tricks_on_real_robot,
        )
        safe = SafeMove(robot, cfg.safety)
    elif args.robot in ("sim2d", "sim3d"):
        person = LivePerson()
        start = Pose2D(-args.dog_start, 0.0, 0.0)  # the laptop camera is at (0, 0)
        if args.robot == "sim3d":
            print("starting the 3D Go2 (a few seconds)...")
            world = make_live_world3d(person, cfg, robot_start=start)
        else:
            world = LiveWorld(person, cfg, robot_start=start)
        runner = SimRunner(world.scenario, cfg, ctrl, world=world, lidar=args.lidar)
        robot, safe = runner.robot, runner.safe
    else:
        person, world, runner = None, None, None
        robot = MockRobot()
        safe = SafeMove(robot, cfg.safety)

    view, screen, pygame = None, None, None
    if not args.headless:
        import pygame

        from companion.sim.view2d import View2D

        pygame.init()
        if runner is not None:  # camera + sim view side by side
            cam_w, cam_h = 640, 480
            screen = pygame.display.set_mode((1300, 560))
        else:  # real robot / mock: the camera picture gets the whole window (16:9)
            cam_w, cam_h = 1152, 648
            screen = pygame.display.set_mode((cam_w + 20, cam_h + 100))
        pygame.display.set_caption("Go2 Companion - webcam + sim dog")
        if runner is not None:
            view = View2D(surface=screen.subsurface((660, 0, 640, 560)), px_per_m=60)
        font = pygame.font.SysFont("consolas,menlo,monospace", 16)

    viewer = None
    if args.robot == "sim3d" and not args.headless:
        import mujoco
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(world.model, world.data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = world.model.body("base_link").id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 4.0, -25.0, 180.0

    lidar_src, fusion = None, None
    if args.lidar_net:
        if runner is not None:
            raise SystemExit("--lidar-net is for the real robot / mock, not the sims (use --lidar)")
        from companion.io.net_lidar import NetLidarSource, parse_lidar_net
        from companion.perception.fusion import TargetFusion

        lidar_src = NetLidarSource(*parse_lidar_net(args.lidar_net))
        fusion = TargetFusion(lost_s=cfg.safety.lost_target_stop_s)
        print(f"LiDAR: connected to {args.lidar_net} (camera + LiDAR fusion on)")
    last_lidar_seq, last_cam_t, lidar_people_n, last_cam_seen = -1, None, 0, -1e9
    sent = None

    thread.start()
    t0_wall = time.perf_counter()
    last_res_t, last_print = None, 0.0
    last_draw, last_draw_t = 0.0, None
    fired: list[str] = []  # commands since the last logged frame (for the story video)
    last_ignored = None
    running = True
    while running:
        now = time.monotonic()
        res = thread.latest()
        while not thread.commands.empty():
            cmd = thread.commands.get_nowait()
            out = behaviour.command(cmd)
            fired.append(cmd.name)
            apply(out, perception, robot)

        if pygame is not None:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    ch = ev.unicode.lower() if ev.unicode else ""
                    if ev.key == pygame.K_ESCAPE or ch == "q":
                        running = False
                    elif ch == "k":
                        safe.kill()
                    elif ch == "r":
                        safe.reset()
                    elif ev.key == pygame.K_SPACE:
                        apply(behaviour.key(" ", now), perception, robot)
                        fired.append("key:stop")
                    elif ch:
                        out = behaviour.key(ch, now)
                        if out is not None:
                            fired.append(f"key:{KEYBOARD.get(ch, ch)}")
                        apply(out, perception, robot)

        visible = res is not None and res.person is not None
        follow = res.person if visible else None  # what the robot follows
        if fusion is not None:  # camera says WHO, LiDAR says WHERE
            from companion.perception.lidar_people import detect_people

            seq, pts = lidar_src.latest()
            cands = detect_people(pts) if pts is not None and seq != last_lidar_seq else []
            if pts is not None and seq != last_lidar_seq:
                lidar_people_n = len(cands)
            last_lidar_seq = seq
            cam_new = follow if (follow is not None and res.t != last_cam_t) else None
            if cam_new is not None:
                last_cam_t = res.t
            if res is not None and not res.target_locked:
                fusion.reset()  # nobody locked: nothing to track
            if cam_new is not None:
                last_cam_seen = now
            ego = (sent.vx, sent.vy, sent.vyaw) if sent is not None else (0.0, 0.0, 0.0)
            follow = fusion.update(cam_new, cands, now, ego)
            if follow is not None and now - last_cam_seen > LIDAR_ONLY_MAX_S:
                fusion.reset()  # LiDAR alone too long: could be a pillar, not you
                follow = None
            visible = follow is not None
        dist = math.hypot(follow.x, follow.y) if visible else None
        apply(
            behaviour.perception(now, res is not None and res.target_locked, visible, dist),
            perception,
            robot,
        )

        if runner is not None:  # move YOU in the sim, then run the sim up to wall time
            if visible:
                p_world = camera_to_world(res.person)
                person.update(p_world.x, p_world.y, res.t)
            person.hidden = not visible
            target = time.perf_counter() - t0_wall
            while world.t < target:
                runner.step()
            sent = runner.last_log.sent if runner.last_log else None
        else:  # mock / go2: the camera is the robot's own camera
            p = follow
            safe.update_target(p)
            sent = safe.command(ctrl(p, now))
            safe.tick()

        if res is not None and res.t != last_res_t:
            last_res_t = res.t
            if live and sent is not None and (sent.vx or sent.vy or sent.vyaw):
                latency.add(time.monotonic() - res.t)
            if events:
                events.write(t=res.t, state=behaviour.state.value, mode=behaviour.mode,
                             gesture=res.gesture, person=None if not visible else
                             [follow.x, follow.y, follow.heading],
                             camera_person=None if res.person is None else
                             [res.person.x, res.person.y],
                             source=fusion.source if fusion is not None else "camera",
                             lidar_people=lidar_people_n,
                             sent=None if sent is None else [sent.vx, sent.vy, sent.vyaw],
                             blocked=safe.last_stop_reason, commands=fired,
                             age=round(time.monotonic() - res.t, 3),  # picture age when used [s]
                             ignored=None if behaviour.last_ignored == last_ignored
                             else list(behaviour.last_ignored[:2]))  # fmt: skip
            fired, last_ignored = [], behaviour.last_ignored  # also without --record

        if args.robot in ("mock", "go2") and now - last_print > 0.5:
            last_print = now
            s = (
                "BLOCKED " + str(safe.last_stop_reason)
                if sent is None
                else (f"vx {sent.vx:+.2f} vy {sent.vy:+.2f} vyaw {sent.vyaw:+.2f}")
            )
            print(f"{behaviour.state.value:8s} {behaviour.mode:10s} {s}")

        redraw = screen is not None and (
            runner is not None or res is None or res.t != last_draw_t or now - last_draw >= 0.2
        )  # robot/mock: redraw only for a new picture (scaling a big picture 100x/s
        #     stole CPU from the camera thread: 3.5 -> 2.5 pictures/s)
        if redraw:
            last_draw, last_draw_t = now, None if res is None else res.t
            screen.fill((250, 250, 247))
            if res is not None:
                rgb = np.ascontiguousarray(res.image[:, :, ::-1])
                surf = pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")
                w = cam_w
                h = min(cam_h, int(w * rgb.shape[0] / rgb.shape[1]))  # keep the picture's shape
                w = int(h * rgb.shape[1] / rgb.shape[0])
                scale = pygame.transform.smoothscale if runner is not None else pygame.transform.scale
                screen.blit(scale(surf, (w, h)), (10, 10))
            if view is not None:
                view.draw(runner, behaviour.mode, cfg.modes.modes[behaviour.mode], False)
            status = (
                f"{behaviour.state.value}  mode {behaviour.mode}"
                f"{'  KILLED' if safe.is_killed else ''}   "
                "L lock  F follow  SPACE stop  X pause  P photo  N mode  K kill  Q quit"
            )
            screen.blit(font.render(status, True, (30, 30, 30)), (10, cam_h + 20))
            if behaviour.state.value in ("IDLE", "LOCKING"):  # nobody is the boss yet
                hint = "no boss yet: show index finger up (or press L) to lock someone"
                screen.blit(font.render(hint, True, (0, 90, 200)), (10, cam_h + 45))
            ign = behaviour.last_ignored
            if ign and now - ign[2] < 4.0:
                msg = f"ignored {ign[0]}: {ign[1]}"
                screen.blit(font.render(msg, True, (200, 30, 30)), (10, cam_h + 70))
            if behaviour.state.value == "PAUSED":
                big = pygame.font.SysFont(None, 56)
                screen.blit(big.render("PAUSED - cross arms again", True, (200, 30, 30)), (20, 20))
            pygame.display.flip()
        if viewer is not None:
            if viewer.is_running():
                viewer.sync()
            else:
                running = False  # 3D window closed

        if thread.finished and (res is None or not live):
            running = False
        time.sleep(0.01)

    thread.stop()
    thread.join(timeout=2)
    robot.stop()  # always end with a stop
    source.close()
    if events:
        events.close()
    if viewer is not None:
        viewer.close()
    if pygame is not None:
        pygame.quit()
    print(latency.summary())
    if runner is not None:
        print(runner.summary())


if __name__ == "__main__":
    main()
