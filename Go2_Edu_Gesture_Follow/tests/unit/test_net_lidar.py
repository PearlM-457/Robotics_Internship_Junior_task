"""Go2 L1 LiDAR over Wi-Fi: Jetson sender format, robot-frame transform, laptop reader."""

import importlib.util
import math
import socket
import threading
import time
from pathlib import Path

import numpy as np

from companion.io.net_lidar import NetLidarSource, parse_lidar_net

P = Path(__file__).resolve().parents[2] / "tools" / "jetson" / "lidar_sender.py"
spec = importlib.util.spec_from_file_location("lidar_sender", P)
sender = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sender)


def test_parse():
    assert parse_lidar_net("192.168.50.170") == ("192.168.50.170", 5007)
    assert parse_lidar_net("10.0.0.1:6000") == ("10.0.0.1", 6000)


def test_odom_points_become_robot_points():
    # robot at (1, 2) facing +y (yaw 90 deg); a point 1 m in front of it in odom = (1, 3)
    pts = np.array([[1.0, 3.0, 0.32]], np.float32)
    r = sender.to_robot(pts, [1.0, 2.0, 0.32], math.pi / 2)
    assert np.allclose(r, [[1.0, 0.0, 0.0]], atol=1e-5)


def test_only_useful_points_are_sent():
    pts = np.array([[0.1, 0, 0], [2, 0, 0], [2, 0, -0.3], [9, 0, 0], [2, 0, 2.0]], np.float32)
    out = sender.keep_useful(pts)
    assert out.shape == (1, 3) and np.allclose(out[0], [2, 0, 0])


def test_scans_go_from_jetson_to_laptop():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    pts = np.array([[2.0, 0.1, 0.5], [2.1, -0.1, 0.6]], np.float32)

    def serve():
        conn, _ = server.accept()
        for _ in range(5):
            conn.sendall(sender.encode(pts))
            time.sleep(0.05)
        time.sleep(1.0)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    src = NetLidarSource("127.0.0.1", port)
    got = None
    t = time.monotonic()
    while got is None and time.monotonic() - t < 3:
        _, got = src.latest()
        time.sleep(0.02)
    assert got is not None and np.allclose(got, pts, atol=1e-2)  # float16 on the wire
    time.sleep(0.8)
    assert src.latest()[1] is None  # stale after FRESH_S: not used any more
    src.close()
    server.close()


def test_a_person_in_the_sent_points_is_found():
    from companion.perception.lidar_people import detect_people

    rng = np.random.default_rng(0)
    # a person 2 m ahead: legs at 0.15-0.5 m above ground, torso at 0.8-1.2 m (ground z = -0.32)
    ang = rng.uniform(0, 2 * np.pi, 300)
    z = rng.uniform(-0.32 + 0.15, -0.32 + 1.2, 300)
    body = np.c_[2.0 + 0.15 * np.cos(ang), 0.15 * np.sin(ang), z].astype(np.float32)
    pts = sender.keep_useful(body)
    cands = detect_people(pts)
    assert any(abs(c.x - 2.0) < 0.3 and abs(c.y) < 0.3 for c in cands)


def test_lidar_confirms_the_person_even_when_the_camera_distance_is_off():
    from companion.interfaces import Person
    from companion.perception.fusion import TargetFusion
    from companion.perception.lidar_people import Candidate

    f = TargetFusion()
    cam = Person(x=2.16, y=0.1, heading=0.0, confidence=0.9, track_id=1, t=0.0)  # cut off: wrong
    lidar = [Candidate(1.25, 0.06, 0.3, 30), Candidate(3.5, 0.2, 0.5, 80)]  # you + the wall
    p = f.update(cam, lidar, 0.0)
    assert f.source == "camera+lidar" and abs(p.x - 1.25) < 0.01  # you, not the wall


def test_record_never_overwrites_a_run(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps"))
    from run_pipeline import free_folder

    run = tmp_path / "run"
    assert free_folder(run) == run
    run.mkdir()
    (run / "events.jsonl").write_text("x")
    assert free_folder(run) == tmp_path / "run_2"
