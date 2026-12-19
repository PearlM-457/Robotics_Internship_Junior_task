"""Rule-based gestures: heart, crossed arms, dance, and which hand made a gesture."""

import math

import numpy as np

from companion.gestures.rules import DanceDetector, crossed_arms, hand_side, heart
from companion.perception.detector import Detection

# Person facing the camera, box 100..300 x 0..400. Their LEFT shoulder is on image RIGHT.
BASE = {5: (240, 100), 6: (160, 100), 9: (250, 260), 10: (150, 260), 11: (230, 220),
        12: (170, 220)}  # fmt: skip


def person(**moved) -> Detection:
    """A Detection with keypoints from BASE; moved={"lw": (x, y), "rw": (x, y)}."""
    kp = np.zeros((17, 3))
    pts = dict(BASE)
    if "lw" in moved:
        pts[9] = moved["lw"]
    if "rw" in moved:
        pts[10] = moved["rw"]
    for i, (x, y) in pts.items():
        kp[i] = (x, y, 0.9)
    return Detection((100, 0, 300, 400), 0.9, kp)


def hand(wrist, index_tip, thumb_tip):
    """21 landmarks; only wrist, thumb tip, index tip and middle knuckle matter here."""
    pts = [wrist] * 21
    pts[4], pts[8], pts[9] = thumb_tip, index_tip, (wrist[0], wrist[1] - 40)
    return pts


def test_heart_needs_two_touching_hands_index_on_top():
    left = hand((170, 260), (198, 200), (198, 245))
    right = hand((230, 260), (202, 200), (202, 245))
    assert heart([left, right])
    assert not heart([left])  # one hand
    apart = hand((330, 260), (302, 200), (302, 245))
    assert not heart([left, apart])  # not touching
    upside = hand((230, 260), (202, 245), (202, 200))
    assert not heart([hand((170, 260), (198, 245), (198, 200)), upside])  # thumbs on top


def test_crossed_arms():
    assert crossed_arms(person(lw=(175, 170), rw=(225, 170)))  # wrists swapped, chest height
    assert not crossed_arms(person())  # arms hanging down
    assert not crossed_arms(person(lw=(175, 40), rw=(225, 40)))  # above the head


def test_hand_side_uses_the_nearest_wrist():
    det = person()
    assert hand_side(det, (248, 258)) == "left"
    assert hand_side(det, (152, 262)) == "right"
    assert hand_side(det, (400, 50)) is None  # nobody's hand


def test_dance_needs_hands_up_and_swaying():
    dance = DanceDetector(window_s=2.0)
    fired = False
    for i in range(90):  # 3 s at 30 fps, swaying 1 Hz with hands up
        t = i / 30
        dx = 40 * math.sin(2 * math.pi * t)
        fired |= dance.update(person(lw=(240 + dx, 60), rw=(160 + dx, 60)), t)
    assert fired
    still = DanceDetector(window_s=2.0)
    assert not any(still.update(person(lw=(240, 60), rw=(160, 60)), i / 30) for i in range(90))
    down = DanceDetector(window_s=2.0)
    assert not any(
        down.update(person(lw=(250 + 40 * math.sin(i / 5), 260), rw=(150, 260)), i / 30)
        for i in range(90)
    )


def test_two_palms_from_the_body():
    from companion.gestures.rules import two_palms_body

    # facing the camera: person's LEFT on image right. Shoulders y=100, elbows y=170.
    kp = np.zeros((17, 3))
    for i, (x, y) in {
        5: (240, 100),
        6: (160, 100),
        7: (270, 170),
        8: (130, 170),
        9: (290, 120),
        10: (110, 120),
        11: (230, 220),
        12: (170, 220),
    }.items():
        kp[i] = (x, y, 0.9)  # fmt: skip
    det = Detection((90, 0, 310, 400), 0.9, kp)
    assert two_palms_body(det) is None  # forearms up, hands at chest/shoulder, apart
    kp2 = kp.copy()
    kp2[9, 1] = kp2[10, 1] = 50  # hands above the shoulders: that's the dance zone
    assert two_palms_body(Detection(det.box, 0.9, kp2)) is not None
    kp3 = kp.copy()
    kp3[9, 0], kp3[10, 0] = 180, 220  # crossed
    assert two_palms_body(Detection(det.box, 0.9, kp3)) is not None
    kp4 = kp.copy()
    kp4[9, 1] = kp4[10, 1] = 260  # hands hanging down
    assert two_palms_body(Detection(det.box, 0.9, kp4)) is not None


def test_arm_out_measured_against_shoulders():
    from companion.gestures.recognizer import arm_out_check

    kp = np.zeros((17, 3))
    for i, (x, y) in {
        5: (240, 100),
        6: (160, 100),
        7: (310, 105),
        8: (150, 170),
        9: (380, 108),
        10: (150, 240),
    }.items():
        kp[i] = (x, y, 0.9)  # fmt: skip
    det = Detection((100, 0, 400, 300), 0.9, kp)  # upper body only in the picture
    assert arm_out_check(det)[0] == "arm_out_left"
    kp[9] = (280, 105, 0.9)  # hand pulled in
    assert arm_out_check(Detection(det.box, 0.9, kp))[0] is None


def test_hands_in_front_of_the_chest_are_not_a_pause():
    """Hands passing the chest between gestures (wrists near the middle, not crossed)."""
    kp = np.zeros((17, 3))
    for i, (x, y, v) in {
        5: (240, 100, 0.9),
        6: (160, 100, 0.9),
        7: (275, 170, 0.8),
        8: (125, 170, 0.8),
        9: (215, 160, 0.4),
        10: (185, 160, 0.4),
        11: (230, 220, 0.9),
        12: (170, 220, 0.9),
    }.items():
        kp[i] = (x, y, v)  # fmt: skip
    assert not crossed_arms(Detection((100, 0, 300, 400), 0.9, kp))
    kp[9, 0], kp[10, 0] = 180, 220  # now really crossed (each wrist past the middle)
    assert crossed_arms(Detection((100, 0, 300, 400), 0.9, kp))


def test_hand_side_with_unsure_wrists_uses_the_shoulders():
    det = person()
    det.keypoints[9, 2] = det.keypoints[10, 2] = 0.1  # wrists too unsure to use
    assert hand_side(det, (265, 120)) == "left"  # image right of the body = person's left
    assert hand_side(det, (135, 120)) == "right"
    assert hand_side(det, (200, 120)) is None  # in front of the middle: unsure


def test_hand_side_with_a_less_sure_wrist():
    det = person()
    det.keypoints[9, 2] = 0.3  # left wrist only 30 % sure: still used
    assert hand_side(det, (248, 258)) == "left"


def test_pushing_palms_count_as_two_palms():
    from companion.gestures.rules import two_palms_body

    kp = np.zeros((17, 3))  # forearms toward the camera: wrists level with the elbows
    for i, (x, y, v) in {
        5: (240, 100, 0.9),
        6: (160, 100, 0.9),
        7: (255, 150, 0.6),
        8: (145, 150, 0.6),
        9: (250, 145, 0.4),
        10: (150, 145, 0.4),
        11: (230, 220, 0.9),
        12: (170, 220, 0.9),
    }.items():
        kp[i] = (x, y, v)  # fmt: skip
    assert two_palms_body(Detection((90, 0, 310, 400), 0.9, kp)) is None


def test_arm_out_with_the_hand_out_of_the_picture():
    from companion.gestures.recognizer import arm_out_check

    kp = np.zeros((17, 3))
    for i, (x, y, v) in {
        5: (240, 100, 0.9),
        6: (160, 100, 0.9),
        7: (310, 104, 0.6),
        8: (150, 170, 0.9),
        9: (0, 0, 0.0),
        10: (150, 240, 0.9),
    }.items():
        kp[i] = (x, y, v)  # fmt: skip
    assert arm_out_check(Detection((100, 0, 330, 300), 0.9, kp))[0] == "arm_out_left"
    kp[7] = (250, 170, 0.6)  # elbow down by the side (hand on hip): not arm out
    assert arm_out_check(Detection((100, 0, 330, 300), 0.9, kp))[0] is None
