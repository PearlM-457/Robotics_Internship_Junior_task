"""The whole chain with a fake camera, fake detector and fake gestures (no models needed).

Story: a person stands 2 m in front of the camera, raises an index finger (lock), shows a
thumb up (follow) and walks away; the sim dog must follow. Then an open palm (stop):
the dog must stop.
"""

import numpy as np

from companion.behaviour.state_machine import Behaviour, State
from companion.config import load_all
from companion.control.follow_controller import FollowController
from companion.gestures.recognizer import GestureResult
from companion.interfaces import Frame
from companion.perception.detector import Detection
from companion.pipeline import (
    BehaviourController,
    LivePerson,
    LiveWorld,
    Perception,
    camera_to_world,
)
from companion.sim.geometry import Pose2D
from companion.sim.runner import SimRunner

W, H, FPS = 640, 480, 15


def person_box(distance_m: float, k: float) -> Detection:
    """A standing person straight ahead, walking away (left shoulder on the image left)."""
    h = k / distance_m
    cx, top = W / 2, H / 2 - h / 2
    kp = np.zeros((17, 3))
    sw = 0.23 * h / 2
    kp[5] = [cx - sw, top + 0.2 * h, 0.9]
    kp[6] = [cx + sw, top + 0.2 * h, 0.9]
    return Detection((cx - 0.15 * h, top, cx + 0.15 * h, top + h), 0.9, kp)


class Script:
    """Where the person is and which gesture they show, over time."""

    def distance(self, t):  # stands at 2 m until 3 s, then walks away at 0.3 m/s
        return 2.0 if t < 3.0 else 2.0 + 0.3 * (t - 3.0)

    def gesture(self, t):
        if 0.5 <= t < 1.5:
            return "Pointing_Up"
        if 2.0 <= t < 3.0:
            return "Thumb_Up"
        if 12.0 <= t < 13.0:
            return "Open_Palm"
        return None


def test_lock_follow_walk_stop():
    cfg = load_all()
    script = Script()
    clock = {"t": 0.0}
    k = 700.0
    detector = lambda img: [person_box(script.distance(clock["t"]), k)]  # noqa: E731

    def recognizer(img, t, roi=None):
        g = script.gesture(t)
        return GestureResult(g, 0.95 if g else 0.0)

    perception = Perception(cfg, detector, recognizer, "webcam")
    perception.k = k
    behaviour = Behaviour("behind", 1.0, 8.0)
    ctrl = BehaviourController(behaviour, FollowController(cfg.modes, "behind"))
    live = LivePerson()
    world = LiveWorld(live, cfg, robot_start=Pose2D(0.0, 0.0, 0.0))
    runner = SimRunner(world.scenario, cfg, ctrl, world=world)

    states, x_at = [], {}
    img = np.zeros((H, W, 3), np.uint8)
    for i in range(int(16 * FPS)):
        t = i / FPS
        clock["t"] = t
        res = perception.process(Frame(img, t))
        for c in res.commands:
            out = behaviour.command(c)
            if out.request_lock:
                perception.request_lock()
        out = behaviour.perception(t, res.target_locked, res.person is not None)
        if res.person is not None:
            pw = camera_to_world(res.person)
            live.update(pw.x, pw.y, t)
        live.hidden = res.person is None
        while world.t < t + 1 / FPS:
            runner.step()
        states.append(behaviour.state)
        x_at[round(t, 1)] = world.robot.x

    assert State.LOCKING in states and State.FOLLOW in states
    assert behaviour.state == State.STOPPED  # the palm at t = 12 s
    assert x_at[11.0] > x_at[3.0] + 1.0  # followed the person away
    assert abs(world.vel[0]) < 0.05  # and really stopped
    assert x_at[15.9] - x_at[14.0] < 0.15  # stays stopped
