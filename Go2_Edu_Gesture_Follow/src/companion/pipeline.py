"""The full chain: frames -> perception + gestures -> behaviour -> controller -> SafeMove.

Used by apps/run_pipeline.py (live) and apps/replay.py (recordings), and in tests with
fake detectors. Perception runs in its own thread and publishes only its LATEST result
(no growing queue); Commands go through a small queue so none is lost.

--robot sim2d: the webcam acts as a fixed camera placed at the origin of the 2D world,
looking along +x. Your measured position becomes the "person" in the sim, and the sim
dog follows you using its own (fake) camera, exactly as in the scripted scenarios.
--robot mock: the webcam IS the robot's camera; commands are only printed.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from companion.behaviour.state_machine import Behaviour
from companion.config import CONFIG_DIR, AppConfig
from companion.control.follow_controller import FollowController
from companion.gestures.hand_shapes import HandShapeClassifier
from companion.gestures.mapping import GestureDebouncer
from companion.gestures.recognizer import GestureResult
from companion.gestures.rules import DanceDetector, read_gesture
from companion.interfaces import Command, Frame, Person, VelocityCmd
from companion.io.photos import PhotoTaker
from companion.perception.detector import Detection
from companion.perception.distance import PersonEstimator, load_k
from companion.perception.draw import INFO, OTHER, TARGET, label
from companion.perception.reid import Gallery
from companion.perception.tracker import Track, Tracker
from companion.sim.geometry import Pose2D
from companion.sim.scenarios import Scenario
from companion.sim.world2d import World2D

log = logging.getLogger(__name__)

Detector = Callable[[np.ndarray], list[Detection]]
Recognizer = Callable[..., GestureResult]


# ---------------------------------------------------------------------- perception


@dataclass
class PerceptionResult:
    """One processed frame."""

    t: float  # capture time [s]
    image: np.ndarray  # annotated BGR frame
    person: Person | None  # locked target, in the CAMERA's frame (None if not visible)
    target_locked: bool
    gesture: str | None
    progress: float  # gesture hold progress 0..1
    commands: list[Command] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    processed_at: float = 0.0  # time.monotonic() when done (for latency)


class Perception:
    """Detector + tracker + distance + gestures for one camera."""

    def __init__(
        self,
        cfg: AppConfig,
        detector: Detector,
        recognizer: Recognizer | None,
        camera: str = "webcam",
        config_dir: Path | None = None,
    ) -> None:
        d = cfg.default
        self.cfg = d
        self.detector, self.recognizer = detector, recognizer
        self.tracker = Tracker(d.perception.track_iou_min, d.perception.track_max_lost)
        self.debouncer = GestureDebouncer(d.gestures)
        self.camera = camera
        self.k = load_k(camera, (config_dir or CONFIG_DIR) / "calibration.yaml")
        self.estimator: PersonEstimator | None = None
        self._lock_requested = False
        self._unlock_requested = False
        self.gallery = Gallery(d.perception.reid_threshold)
        self.dance = DanceDetector()
        self.shapes = HandShapeClassifier.load(Path(d.models.hand_shapes))
        self.photos = PhotoTaker(d.photos)
        self._photo_requested = False
        self.use_reid = True
        self._reid_since: float | None = None  # target track lost at this time, searching
        self.reid_events: list[tuple[float, int, float]] = []  # (t, new track id, score)

    def request_lock(self) -> None:
        self._lock_requested = True

    def request_unlock(self) -> None:
        self._unlock_requested = True

    def request_photo(self) -> None:
        """Start the photo countdown at the next frame (called from the main thread)."""
        self._photo_requested = True

    def process(self, frame: Frame) -> PerceptionResult:
        img, t = frame.image, frame.t
        d = self.cfg
        if self.estimator is None:
            go2 = self.camera == "go2"
            self.estimator = PersonEstimator(
                img.shape[1],
                d.camera.hfov_go2_deg if go2 else d.camera.hfov_webcam_deg,
                d.perception.person_height_m,
                d.perception.camera_x_go2_m if go2 else d.perception.camera_x_webcam_m,
                self.k,
                image_height=img.shape[0],
            )
        had_target = self.tracker.target_id is not None and self.tracker.target_exists
        tracks = self.tracker.update(self.detector(img), t)
        if self._unlock_requested:
            self.tracker.unlock()
            self.gallery.reset()
            self._reid_since = None
            self._unlock_requested = False
        if self._lock_requested and self.tracker.lock_nearest_center(img.shape[1]) is not None:
            self._lock_requested = False
            self.gallery.reset()
            self._reid_since = None
        self._reidentify(img, t, had_target)

        target = self.tracker.target
        if target is not None:
            self.gallery.update(img, target.det)
        person = self.estimator.person(target.det, target.track_id, t) if target else None

        name, score, res = self._gesture(img, t, target)
        cmd = self.debouncer.update(name, score, t)

        if self._photo_requested:
            self._photo_requested = False
            self.photos.start(t)
        photo_msg = self.photos.update(t, img)  # saves the clean frame, before drawing
        annotated = self._draw(img.copy(), tracks, person, res, name)
        if photo_msg:
            label(annotated, photo_msg, (8, annotated.shape[0] // 2), (0, 0, 190), scale=1.0)
        searching = self._reid_since is not None
        return PerceptionResult(
            t=t, image=annotated, person=person,
            target_locked=self.tracker.target_exists or searching,
            gesture=name, progress=self.debouncer.progress(t), commands=[cmd] if cmd else [],
            tracks=tracks, processed_at=time.monotonic(),
        )  # fmt: skip

    def _gesture(self, img: np.ndarray, t: float, target: Track | None):
        """The raw gesture this frame, in priority order:
        crossed arms > heart > dance > arm out > MediaPipe hand gesture.
        While a boss is locked but not visible, nobody's gestures count (owner protection).
        """
        none = (None, 0.0, GestureResult(None, 0.0))
        boss_locked = self.tracker.target_id is not None or self._reid_since is not None
        if boss_locked and target is None:
            self.dance.reset()
            return none
        if target is None:  # nobody is the boss yet: whoever stands nearest the centre may
            target = self.tracker.nearest_center(img.shape[1])  # gesture (and get locked)
        det = target.det if target is not None else None
        g = self.cfg.gestures
        return read_gesture(self.recognizer, img, t, det, self.dance, g.only_target,
                            self.shapes, g.shape_min_prob)  # fmt: skip

    def _reidentify(self, img: np.ndarray, t: float, had_target: bool) -> None:
        """If the locked track just died, look for the same person among new tracks."""
        if not self.use_reid or self.gallery.model is None:
            return
        if had_target and not self.tracker.target_exists and self._reid_since is None:
            self._reid_since = t
            log.info("target track lost: re-ID search started")
        if self._reid_since is None:
            return
        if t - self._reid_since > self.cfg.perception.reid_window_s:
            log.info("re-ID gave up")
            self._reid_since = None
            self.tracker.unlock()
            return
        candidates = [(tid, tr.det) for tid, tr in self.tracker.tracks.items() if tr.lost == 0]
        tid, score = self.gallery.best_match(img, candidates)
        if tid is not None:
            self.tracker.lock(tid)
            self._reid_since = None
            self.reid_events.append((t, tid, score))
            log.info("re-ID: locked track %d again (similarity %.2f)", tid, score)

    def _draw(self, img, tracks, person, res, gesture) -> np.ndarray:
        for tr in tracks:
            is_t = tr.track_id == self.tracker.target_id
            color = TARGET if is_t else OTHER
            x1, y1, x2, y2 = map(int, tr.det.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if is_t else 2)
            label(img, f"#{tr.track_id}", (x1, y1 - 24), color)
        for hand in res.hands or []:  # every hand MediaPipe found (both, if it sees both)
            for x, y in hand:
                cv2.circle(img, (int(x), int(y)), 2, (255, 160, 0), -1)
        for x, y in res.landmarks or []:  # the hand whose gesture counts this frame
            cv2.circle(img, (int(x), int(y)), 3, (0, 200, 255), -1)
        if res.hands:
            n = len(res.hands)
            label(img, f"hands seen: {n}", (img.shape[1] - 170, 8), INFO, scale=0.6)
        if person is not None:
            txt = (
                f"target {math.hypot(person.x, person.y):.1f} m "
                f"{math.degrees(math.atan2(person.y, person.x)):+.0f} deg"
            )
            label(img, txt, (8, img.shape[0] - 30), TARGET, scale=0.6)
        if gesture:
            label(img, gesture, (8, 8), INFO, scale=0.7)
        return img


class PerceptionThread(threading.Thread):
    """Reads frames and runs Perception; keeps only the latest result."""

    def __init__(self, source, perception: Perception) -> None:
        super().__init__(daemon=True)
        self.source, self.perception = source, perception
        self._latest: PerceptionResult | None = None
        self._lock = threading.Lock()
        self.commands: queue.Queue[Command] = queue.Queue(maxsize=32)
        self.running = True
        self.finished = False

    def run(self) -> None:
        try:
            while self.running:
                frame = self.source.read()
                if frame is None:
                    break
                res = self.perception.process(frame)
                for c in res.commands:
                    try:
                        self.commands.put_nowait(c)
                    except queue.Full:
                        log.warning("command queue full, dropped %s", c.name)
                with self._lock:
                    self._latest = res
        finally:
            self.finished = True

    def latest(self) -> PerceptionResult | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self.running = False


# ---------------------------------------------------------------------- live 2D world


class LivePerson:
    """A 'person path' whose pose comes from webcam measurements (time argument ignored).

    Laptop demo: people face the laptop while they walk around in front of it, so the
    measured facing direction would put "behind you" on the far side of you. Instead,
    the facing direction is the direction you WALK (smoothed); standing still keeps the
    last one, starting with "walking away from the laptop" (+x). Positions are smoothed
    because webcam distance estimates jitter.
    """

    def __init__(self, tau_s: float = 0.4, walk_speed: float = 0.15) -> None:
        self.pose = Pose2D(2.5, 0.0, 0.0)
        self.hidden = True
        self.tau, self.walk_speed = tau_s, walk_speed
        self._t: float | None = None
        self._v = (0.0, 0.0)

    def update(self, x: float, y: float, t: float) -> None:
        """New measurement (world frame = camera frame), smoothed."""
        if self._t is None or t - self._t > 1.0:  # first sighting or after a gap: jump there
            self.pose, self._t, self._v = Pose2D(x, y, self.pose.yaw), t, (0.0, 0.0)
            return
        dt = max(t - self._t, 1e-3)
        self._t = t
        a = dt / (self.tau + dt)
        nx, ny = self.pose.x + a * (x - self.pose.x), self.pose.y + a * (y - self.pose.y)
        vx, vy = (nx - self.pose.x) / dt, (ny - self.pose.y) / dt
        self._v = (self._v[0] + a * (vx - self._v[0]), self._v[1] + a * (vy - self._v[1]))
        yaw = self.pose.yaw
        if math.hypot(*self._v) > self.walk_speed:  # walking: face where you go
            yaw = math.atan2(self._v[1], self._v[0])
        self.pose = Pose2D(nx, ny, yaw)

    def __call__(self, t: float) -> Pose2D:
        return self.pose


class LiveWorld(World2D):
    """World2D whose person comes from the webcam; hidden while the webcam can't see them."""

    def __init__(self, live: LivePerson, cfg: AppConfig, robot_start: Pose2D) -> None:
        self.live = live
        scenario = Scenario("live", duration=1e9, person=live, robot_start=robot_start)
        super().__init__(scenario, cfg.default.sim, cfg.default.camera.hfov_go2_deg)

    def visible(self, snap) -> bool:
        return not self.live.hidden and super().visible(snap)


def make_live_world3d(live: LivePerson, cfg: AppConfig, robot_start: Pose2D):
    """Like LiveWorld, but the dog is the MuJoCo Go2 (World3D). MuJoCo is imported only here."""
    from companion.sim.mujoco_go2.world3d import World3D

    class LiveWorld3D(World3D):
        def __init__(self) -> None:
            self.live = live
            scenario = Scenario("live", duration=1e9, person=live, robot_start=robot_start)
            super().__init__(scenario, cfg.default.sim, cfg.default.camera.hfov_go2_deg)

        def visible(self, snap) -> bool:
            return not self.live.hidden and super().visible(snap)

    return LiveWorld3D()


def camera_to_world(person: Person) -> Pose2D:
    """Webcam at the world origin looking along +x: camera frame = world frame."""
    return Pose2D(person.x, person.y, person.heading)


# ---------------------------------------------------------------------- behaviour + control


class BehaviourController:
    """Runs the follow controller only while the behaviour says so; zero speed otherwise.

    BACKING (two-palms gesture): straight back at back_off_speed, but only while the LiDAR
    shows at least rear_clearance_m free behind the body. No LiDAR, or something behind:
    the back-up is cancelled (STOPPED, reason on screen). SafeMove still checks every
    command (speed limits, lost target, too close).
    """

    def __init__(self, behaviour: Behaviour, follow: FollowController) -> None:
        self.behaviour, self.follow = behaviour, follow
        self._rear: float | None = None  # free space behind [m] from the LiDAR; None = no LiDAR

    @property
    def mode(self) -> str:
        return self.behaviour.mode

    def set_rear_clearance(self, metres: float | None) -> None:
        self._rear = metres
        self.follow.set_rear_clearance(metres)

    def __call__(self, person: Person | None, t: float) -> VelocityCmd:
        if self.follow.mode != self.behaviour.mode:
            self.follow.set_mode(self.behaviour.mode)
        if self.behaviour.output.follow:
            return self.follow(person, t)
        self.follow.reset()
        if self.behaviour.state.value == "BACKING":
            p = self.follow.p
            if self._rear is None:
                self.behaviour.cancel_backing("no LiDAR: can't see behind me, staying put", t)
            elif self._rear < p.rear_clearance_m:
                self.behaviour.cancel_backing(f"something {self._rear:.1f} m behind me", t)
            else:
                return VelocityCmd(-p.back_off_speed, 0.0, 0.0, t)
        return VelocityCmd(0.0, 0.0, 0.0, t)


@dataclass
class LatencyLog:
    """End-to-end latency: frame capture -> command sent [s]."""

    values: list[float] = field(default_factory=list)

    def add(self, seconds: float) -> None:
        self.values.append(seconds)

    def summary(self) -> str:
        if not self.values:
            return "latency: no commands"
        v = np.array(self.values) * 1000
        return (
            f"latency frame->command: median {np.median(v):.0f} ms, "
            f"95 % {np.percentile(v, 95):.0f} ms, n = {len(v)}"
        )
