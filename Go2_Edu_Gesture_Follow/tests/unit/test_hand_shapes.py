"""Unitree-style gestures: rules for greet / photograph, and our hand-shape classifier."""

import numpy as np
import pytest

from companion.gestures.hand_shapes import (
    HandShapeClassifier,
    features,
    greet,
    l_shape,
    photograph,
)


def make_hand(wrist, u, v, extended=("index", "middle", "ring", "pinky"), thumb="out"):
    """21 points in pixels. u = finger direction, v = across the palm (thumb on -v side)."""
    w, u, v = np.array(wrist, float), np.array(u, float), np.array(v, float)
    pts = np.zeros((21, 2))
    pts[0] = w
    mcp2 = w + 35 * u - 50 * v
    pts[1], pts[2] = w + 20 * u - 30 * v, mcp2
    if thumb == "out":  # thumb straight out sideways
        pts[3], pts[4] = mcp2 - 25 * v, mcp2 - 45 * v
    else:  # tucked against the index knuckle
        pts[3], pts[4] = mcp2 + 15 * u + 10 * v, w + 72 * u - 20 * v
    for k, (finger, off) in enumerate([("index", -24), ("middle", -8), ("ring", 8), ("pinky", 24)]):
        mcp = w + 70 * u + off * v
        i = 5 + 4 * k
        pts[i] = mcp
        if finger in extended:
            pts[i + 1], pts[i + 2], pts[i + 3] = mcp + 30 * u, mcp + 50 * u, mcp + 68 * u
        else:
            pts[i + 1], pts[i + 2], pts[i + 3] = mcp + 25 * u, mcp + 20 * u, mcp + 5 * u
    return [tuple(p) for p in pts]


UP, DOWN, RIGHT, LEFT = (0, -1), (0, 1), (1, 0), (-1, 0)


def test_l_shape():
    assert l_shape(make_hand((100, 300), UP, RIGHT, extended=("index",)))
    assert not l_shape(make_hand((100, 300), UP, RIGHT))  # open hand
    assert not l_shape(make_hand((100, 300), UP, RIGHT, extended=("index",), thumb="in"))


def test_photograph_needs_two_l_hands_at_opposite_corners():
    a = make_hand((100, 300), UP, RIGHT, extended=("index",))
    b = make_hand((400, 100), DOWN, LEFT, extended=("index",))
    assert photograph([a, b])
    assert not photograph([a])
    open_b = make_hand((400, 100), DOWN, LEFT)
    assert not photograph([a, open_b])
    side_by_side = make_hand((260, 300), UP, RIGHT, extended=("index",))
    assert not photograph([a, side_by_side])  # not at opposite corners


def test_greet_palms_together_fingers_up():
    a = make_hand((200, 300), UP, LEFT)
    b = make_hand((215, 300), UP, RIGHT)
    assert greet([a, b])
    assert not greet([a])
    apart = make_hand((420, 300), UP, RIGHT)
    assert not greet([a, apart])
    down_a, down_b = make_hand((200, 100), DOWN, RIGHT), make_hand((215, 100), DOWN, LEFT)
    assert not greet([down_a, down_b])  # fingers pointing down


def test_features_ignore_position_size_and_side():
    h = make_hand((100, 300), UP, RIGHT, extended=("index",))
    moved = [(x * 2 + 50, y * 2 - 30) for x, y in h]  # shifted and twice as big
    assert np.allclose(features(h), features(moved))
    mirrored = [(-x, y) for x, y in h]
    assert np.allclose(features(h), features(mirrored, mirror=True))


def _dataset(rng, n=80):
    xs, ys, hands = [], [], []
    for _ in range(n):
        a = rng.normal(0, 0.15)
        u = (np.sin(a), -np.cos(a))
        v = (np.cos(a), np.sin(a))
        wrist = rng.uniform(100, 400, 2)
        for y, ext in ((0, ("index", "middle", "ring", "pinky")), (1, ())):
            h = [tuple(p + rng.normal(0, 2, 2)) for p in np.array(make_hand(wrist, u, v, ext))]
            xs.append(features(h))
            ys.append(y)
            hands.append((h, y))
    return np.array(xs), np.array(ys), hands


def test_classifier_learns_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    x, y, _ = _dataset(rng)
    model = HandShapeClassifier.train(x, y, ["none", "forward"])
    _, _, test = _dataset(np.random.default_rng(2), n=20)
    right = sum(model.predict(h)[0] == ["none", "forward"][lbl] for h, lbl in test)
    assert right / len(test) > 0.95
    path = tmp_path / "m.npz"
    model.save(path)
    again = HandShapeClassifier.load(path)
    h = test[0][0]
    assert again.predict(h) == pytest.approx(model.predict(h))
    assert HandShapeClassifier.load(tmp_path / "missing.npz") is None


def test_two_palms_side_by_side():
    from companion.gestures.hand_shapes import two_palms

    a = make_hand((150, 300), UP, RIGHT)
    b = make_hand((330, 300), UP, LEFT)
    assert two_palms([a, b])
    assert not two_palms([a])  # one palm = stop, not back up
    together = make_hand((215, 300), UP, LEFT)
    assert not two_palms([make_hand((200, 300), UP, LEFT), together])  # that's greet
    fists = make_hand((330, 300), UP, LEFT, extended=())
    assert not two_palms([a, fists])


class _FakeRec:
    def __init__(self, name, hands):
        self.name, self.hands = name, hands

    def __call__(self, img, t, roi):
        from companion.gestures.recognizer import GestureResult

        return GestureResult(self.name, 0.9, self.hands[0], self.hands)


class _SureForward:
    def predict(self, h):
        return "forward", 0.95


def test_bent_hand_called_open_palm_can_be_forward_but_upright_palm_stops():
    from companion.gestures.rules import DanceDetector, read_gesture

    bent = make_hand((200, 300), RIGHT, DOWN)  # fingers forward/sideways, not up
    name, _, _ = read_gesture(_FakeRec("Open_Palm", [bent]), None, 0.0, None,
                              DanceDetector(), True, _SureForward(), 0.8)  # fmt: skip
    assert name == "forward"
    upright = make_hand((200, 300), UP, RIGHT)  # a real stop palm
    name, _, _ = read_gesture(_FakeRec("Open_Palm", [upright]), None, 0.0, None,
                              DanceDetector(), True, _SureForward(), 0.8)  # fmt: skip
    assert name == "Open_Palm"  # stop still wins
