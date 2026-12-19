"""Top-down live view of the 2D sim (pygame), plus a keyboard controller.

Imported only when a window is wanted, so headless runs and tests don't need a display.
"""

from __future__ import annotations

import math

import pygame

from companion.config import ModeOffset
from companion.interfaces import Person, VelocityCmd
from companion.sim.geometry import Pose2D
from companion.sim.runner import SimRunner

BG = (250, 250, 247)
GRID = (226, 226, 220)
INK = (40, 40, 40)
PERSON = (36, 110, 200)
OTHER = (150, 150, 150)
ROBOT = (225, 120, 30)
FOV = (255, 200, 140)
TARGET = (40, 160, 80)
SEEN = (36, 110, 200)
WARN = (200, 40, 40)
LIDAR = (220, 30, 30)

KEY_HELP = (
    "1-5: mode (track, behind, diagonal, side L, side R) | SPACE: kill | R: reset | P: pause"
    " | ESC   (keyboard controller: arrows, A/D)"
)


class KeyboardController:
    """Drive the sim dog by hand. Asks for a bit more than the caps, so you can see
    SafeMove clamp it (shown as 'asked' vs 'sent' on screen)."""

    def __init__(self, vx: float = 0.5, vy: float = 0.4, vyaw: float = 0.8) -> None:
        self.vx, self.vy, self.vyaw = vx, vy, vyaw

    def __call__(self, person: Person | None, t: float) -> VelocityCmd:
        k = pygame.key.get_pressed()
        vx = self.vx * (k[pygame.K_UP] - k[pygame.K_DOWN])
        vy = self.vy * (k[pygame.K_a] - k[pygame.K_d])
        vyaw = self.vyaw * (k[pygame.K_LEFT] - k[pygame.K_RIGHT])
        return VelocityCmd(float(vx), float(vy), float(vyaw), t)


class View2D:
    """Draws the world. The view follows the midpoint between robot and person."""

    def __init__(
        self,
        width: int = 1000,
        height: int = 720,
        px_per_m: float = 70.0,
        surface: pygame.Surface | None = None,
    ) -> None:
        """surface: draw into this (part of a bigger window) instead of opening a window."""
        pygame.init()
        self._own_window = surface is None
        if surface is None:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Go2 Companion — 2D sim")
            surface = self.screen
        else:
            width, height = surface.get_size()
        self.surface = surface
        self.size = (width, height)
        self.scale = px_per_m
        self.font = pygame.font.SysFont("consolas,menlo,monospace", 16)
        self.trail_robot: list[tuple[float, float]] = []
        self.trail_person: list[tuple[float, float]] = []
        self._center = (0.0, 0.0)

    # ---------------------------------------------------------------- coordinates

    def _px(self, x: float, y: float) -> tuple[int, int]:
        """World metres -> screen pixels (x right, y up on screen)."""
        cx, cy = self._center
        w, h = self.size
        return int(w / 2 + (x - cx) * self.scale), int(h / 2 - (y - cy) * self.scale)

    # ---------------------------------------------------------------- drawing

    def _grid(self) -> None:
        cx, cy = self._center
        w, h = self.size
        half_w, half_h = w / 2 / self.scale, h / 2 / self.scale
        for gx in range(int(cx - half_w) - 1, int(cx + half_w) + 2):
            pygame.draw.line(
                self.surface, GRID, self._px(gx, cy - half_h), self._px(gx, cy + half_h)
            )
        for gy in range(int(cy - half_h) - 1, int(cy + half_h) + 2):
            pygame.draw.line(
                self.surface, GRID, self._px(cx - half_w, gy), self._px(cx + half_w, gy)
            )

    def _arrow(self, pose: Pose2D, length: float, color, width: int = 3) -> None:
        tip = pose.moved(length)
        pygame.draw.line(
            self.surface, color, self._px(pose.x, pose.y), self._px(tip.x, tip.y), width
        )

    def _fov(self, runner: SimRunner, reach: float = 3.0) -> None:
        r = runner.world.robot
        hf = runner.world.half_fov
        pts = [self._px(r.x, r.y)]
        for i in range(21):
            a = -hf + 2 * hf * i / 20
            pts.append(self._px(*r.to_world(reach * math.cos(a), reach * math.sin(a))))
        pygame.draw.polygon(self.surface, FOV, pts, 2)

    def _robot(self, pose: Pose2D) -> None:
        length, width = 0.70, 0.31  # Go2 body footprint, roughly [m]
        corners = [
            (length / 2, width / 2),
            (-length / 2, width / 2),
            (-length / 2, -width / 2),
            (length / 2, -width / 2),
        ]
        pygame.draw.polygon(self.surface, ROBOT, [self._px(*pose.to_world(*c)) for c in corners])
        self._arrow(pose, 0.55, INK, 2)

    def _text(self, lines: list[tuple[str, tuple]], x: int = 12, y: int = 10) -> None:
        for text, color in lines:
            self.surface.blit(self.font.render(text, True, color), (x, y))
            y += 20

    def draw(self, runner: SimRunner, mode: str, offset: ModeOffset | None, paused: bool) -> None:
        w = runner.world
        robot, person = w.robot, w.person
        self._center = ((robot.x + person.x) / 2, (robot.y + person.y) / 2)
        self.trail_robot.append((robot.x, robot.y))
        self.trail_person.append((person.x, person.y))
        self.trail_robot, self.trail_person = self.trail_robot[-1500:], self.trail_person[-1500:]

        self.surface.fill(BG)
        self._grid()
        for trail, color in ((self.trail_person, PERSON), (self.trail_robot, ROBOT)):
            if len(trail) > 1:
                pygame.draw.lines(self.surface, color, False, [self._px(*p) for p in trail], 1)
        self._fov(runner)

        if offset is not None and offset.translate:  # where the robot should stand
            tx, ty = person.to_world(offset.dx, offset.dy)
            pygame.draw.circle(self.surface, TARGET, self._px(tx, ty), 8, 2)
            pygame.draw.line(self.surface, TARGET, self._px(tx - 0.1, ty), self._px(tx + 0.1, ty))

        for other in w.others:
            pygame.draw.circle(
                self.surface, OTHER, self._px(other.x, other.y), int(0.25 * self.scale)
            )
        pygame.draw.circle(
            self.surface, PERSON, self._px(person.x, person.y), int(0.25 * self.scale)
        )
        self._arrow(person, 0.5, PERSON)

        if runner.last_lidar is not None:  # fake LiDAR hits: small red dots, 360 deg
            for lx, ly, _ in runner.last_lidar:
                pygame.draw.circle(self.surface, LIDAR, self._px(*robot.to_world(lx, ly)), 2)

        p = runner.latest_person  # what the camera last reported, drawn as a ring
        if p is not None:
            px, py = robot.to_world(p.x, p.y)
            pygame.draw.circle(self.surface, SEEN, self._px(px, py), int(0.32 * self.scale), 1)

        self._robot(robot)
        log = runner.last_log
        if log is not None and log.sent is not None:  # command arrow, scaled 2 m per m/s
            sent = log.sent
            ex, ey = robot.to_world(2 * sent.vx, 2 * sent.vy)
            pygame.draw.line(self.surface, TARGET, self._px(robot.x, robot.y), self._px(ex, ey), 3)

        self._text(self._info(runner, mode, paused))
        if self._own_window:
            self.surface.blit(self.font.render(KEY_HELP, True, INK), (12, self.size[1] - 26))
            pygame.display.flip()

    def _info(self, runner: SimRunner, mode: str, paused: bool) -> list[tuple[str, tuple]]:
        w, log, safe = runner.world, runner.last_log, runner.safe
        total = "" if w.scenario.duration > 1e6 else f" / {w.scenario.duration:.0f}"
        lines = [
            (
                f"{w.scenario.name}  t = {w.t:5.1f}{total} s"
                f"   mode: {mode}{'   [PAUSED]' if paused else ''}",
                INK,
            )
        ]
        lines.append((f"true distance {w.true_distance():.2f} m", INK))
        if log is not None:
            seen = "camera: sees target" if log.seen else "camera: TARGET NOT VISIBLE"
            lines.append((seen, INK if log.seen else WARN))
            if runner.fusion is not None:
                src = runner.fusion.source if runner.latest_person is not None else ""
                tracked = f"tracking with: {src}" if src else "tracking with: - (lost)"
                kind = getattr(runner, "lidar_kind", None) or "3d"
                lines.append((f"LiDAR {kind} on (red dots) | " + tracked, LIDAR))
            else:
                lines.append(("LiDAR off (add --lidar)", (150, 150, 150)))
            if log.requested is not None:
                r = log.requested
                lines.append((f"asked  vx {r.vx:+.2f}  vy {r.vy:+.2f}  vyaw {r.vyaw:+.2f}", INK))
            if log.sent is not None:
                s = log.sent
                lines.append((f"sent   vx {s.vx:+.2f}  vy {s.vy:+.2f}  vyaw {s.vyaw:+.2f}", INK))
            else:
                lines.append((f"BLOCKED by safety: {log.stop_reason}", WARN))
        if safe.is_killed:
            lines.append(("KILLED - press R to reset", WARN))
        if getattr(w, "trick", None):
            lines.append(
                (
                    {
                        "heart": "<3  HEART trick",
                        "dance": "~ DANCING ~",
                        "hello": "o/  HELLO wave",
                    }.get(w.trick[0], w.trick[0]),
                    (200, 40, 120),
                )
            )
        if w.sitting:
            lines.append(("SITTING", INK))
        return lines

    def close(self) -> None:
        pygame.quit()
