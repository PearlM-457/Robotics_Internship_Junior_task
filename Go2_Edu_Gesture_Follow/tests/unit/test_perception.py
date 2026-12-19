"""Detector decoding, tracker, distance / bearing / facing estimates."""

import math
from pathlib import Path

import numpy as np
import pytest

from companion.perception.detector import Detection, decode, letterbox
from companion.perception.distance import PersonEstimator, facing_angle, fit_k, focal_px
from companion.perception.tracker import Tracker, iou

MODEL = Path(__file__).resolve().parents[2] / "data" / "models" / "yolo11n-pose.onnx"


def det(x1, y1, x2, y2, score=0.9, kp=None):
    return Detection((x1, y1, x2, y2), score, kp if kp is not None else np.zeros((17, 3)))


# ---------------------------------------------------------------- detector


def test_letterbox_keeps_aspect():
    img = np.zeros((480, 640, 3), np.uint8)
    out, r, (left, top) = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert r == pytest.approx(1.0) and left == 0 and top == 80


def test_decode_maps_back_and_suppresses_duplicates():
    out = np.zeros((1, 56, 3), np.float32)
    out[0, :5, 0] = [320, 320, 100, 300, 0.9]  # person, in letterboxed pixels
    out[0, :5, 1] = [322, 321, 100, 300, 0.8]  # same person, lower score -> suppressed
    out[0, :5, 2] = [100, 100, 50, 50, 0.1]  # below threshold
    dets = decode(out, r=1.0, pad=(0, 80), conf=0.45, iou=0.5)
    assert len(dets) == 1
    assert dets[0].box == pytest.approx((270, 90, 370, 390))  # y shifted back by the padding


@pytest.mark.skipif(not MODEL.is_file(), reason="model not downloaded")
def test_detector_runs_on_empty_image():
    from companion.perception.detector import PoseDetector

    assert PoseDetector(MODEL)(np.full((480, 640, 3), 128, np.uint8)) == []


# ---------------------------------------------------------------- tracker


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_track_keeps_id_while_moving_and_new_person_gets_new_id():
    tr = Tracker(iou_min=0.25, max_lost=3)
    a = tr.update([det(100, 100, 200, 400)], 0.0)[0].track_id
    b = tr.update([det(110, 100, 210, 400), det(400, 100, 500, 400)], 0.1)
    ids = sorted(t.track_id for t in b)
    assert a in ids and len(ids) == 2


def test_lost_track_is_dropped():
    tr = Tracker(iou_min=0.25, max_lost=2)
    tr.update([det(100, 100, 200, 400)], 0.0)
    for i in range(3):
        tr.update([], 0.1 * (i + 1))
    assert tr.tracks == {}


def test_lock_nearest_center():
    tr = Tracker()
    tr.update([det(0, 0, 100, 300), det(280, 0, 360, 300)], 0.0)
    tid = tr.lock_nearest_center(640)
    assert tr.tracks[tid].det.box[0] == 280
    assert tr.target is not None
    tr.update([], 0.1)
    assert tr.target is None and tr.target_exists  # unseen this frame, track still alive


# ---------------------------------------------------------------- distance, bearing, facing


def test_fit_k_exact():
    k = 900.0
    assert fit_k([(1, k / 1), (2, k / 2), (3, k / 3)]) == pytest.approx(k)


def test_distance_and_bearing():
    est = PersonEstimator(640, 70.0, 1.7, camera_x_m=0.0, k=900.0)
    centred = det(300, 0, 340, 450)  # 450 px tall, image centre
    assert est.distance(centred) == pytest.approx(2.0)
    assert est.bearing(centred) == pytest.approx(0.0)
    right = det(560, 0, 600, 450)  # right of centre -> negative (right) bearing
    assert est.bearing(right) < 0
    p = est.person(right, 7, 1.0)
    assert p.y < 0 and p.track_id == 7 and p.t == 1.0
    assert est.f == pytest.approx(focal_px(640, 70.0))


def keypoints(l_sh_x, r_sh_x, nose_x=None):
    k = np.zeros((17, 3))
    k[5] = [l_sh_x, 100, 0.9]
    k[6] = [r_sh_x, 100, 0.9]
    if nose_x is not None:
        k[0] = [nose_x, 60, 0.9]
    return k


def test_facing_from_shoulders():
    h = 400  # box height; full shoulder width ~ 0.23 * 400 = 92 px
    away = det(0, 0, 100, h, kp=keypoints(250, 342))  # left shoulder on image left
    towards = det(0, 0, 100, h, kp=keypoints(342, 250))  # left shoulder on image right
    assert facing_angle(away) == pytest.approx(0.0, abs=0.05)
    assert abs(facing_angle(towards)) == pytest.approx(math.pi, abs=0.05)
    side = det(0, 0, 100, h, kp=keypoints(298, 302, nose_x=270))  # nose to image left
    assert facing_angle(side) == pytest.approx(math.pi / 2, abs=0.15)
    no_shoulders = det(0, 0, 100, h)
    assert facing_angle(no_shoulders) is None


def _det_with(box, shoulders=None, hips=None):
    import numpy as np

    from companion.perception.detector import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, Detection

    kp = np.zeros((17, 3))
    if shoulders:
        kp[L_SHOULDER] = (shoulders[0], shoulders[2], 0.9)
        kp[R_SHOULDER] = (shoulders[1], shoulders[2], 0.9)
    if hips:
        kp[L_HIP] = (hips[0], hips[2], 0.9)
        kp[R_HIP] = (hips[1], hips[2], 0.9)
    return Detection(box=box, score=0.9, keypoints=kp)


def test_cut_off_person_is_measured_from_the_torso_not_the_box():
    from companion.perception.distance import PersonEstimator

    est = PersonEstimator(1280, 70.0, 1.7, k=1500.0, image_height=720)
    # person ~1.2 m away: box cut off top and bottom (0..720), torso 375 px tall
    det = _det_with((500, 0, 800, 720), shoulders=(560, 740, 100), hips=(600, 700, 475))
    d = est.distance(det)
    assert est.clipped
    assert 1.0 < d < 1.4  # the box alone would say 2.1 m: dangerous, too far
    assert d < 1500 / 720


def test_cut_off_with_no_keypoints_counts_as_close():
    from companion.perception.distance import CLIPPED_NO_KEYPOINTS_M, PersonEstimator

    est = PersonEstimator(1280, 70.0, 1.7, k=1500.0, image_height=720)
    assert est.distance(_det_with((500, 0, 800, 720))) == CLIPPED_NO_KEYPOINTS_M


def test_whole_person_still_uses_the_box_height():
    from companion.perception.distance import PersonEstimator

    est = PersonEstimator(1280, 70.0, 1.7, k=1500.0, image_height=720)
    det = _det_with((500, 100, 700, 600), shoulders=(560, 640, 180), hips=(570, 630, 330))
    assert abs(est.distance(det) - 3.0) < 1e-9 and not est.clipped
