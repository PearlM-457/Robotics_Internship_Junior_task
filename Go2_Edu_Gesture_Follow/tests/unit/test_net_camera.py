"""Camera bridge: pictures go through; a lost camera never freezes the program."""

import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from companion.io.net_camera import NetCameraSource, encode, parse_net_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps"))


def test_net_spec():
    assert parse_net_spec("net:5005") == ("127.0.0.1", 5005)
    assert parse_net_spec("net:10.0.0.2:6000") == ("10.0.0.2", 6000)
    with pytest.raises(ValueError):
        parse_net_spec("net:abc")


def _red(h=48, w=64):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 2] = 200
    return img


def test_pictures_go_through_then_a_lost_bridge_gives_warning_pictures():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    def serve():
        conn, _ = server.accept()
        conn.sendall(encode(_red(), 95))
        conn.close()  # bridge stops

    threading.Thread(target=serve, daemon=True).start()
    src = NetCameraSource("127.0.0.1", port)
    frame = src.read()
    assert frame is not None and frame.image.shape == (48, 64, 3)
    assert abs(int(frame.image[:, :, 2].mean()) - 200) < 10
    t = time.monotonic()
    warn = src.read()  # no more pictures: a warning picture after ~1 s, never a freeze
    assert warn is not None and time.monotonic() - t < 3.0
    assert warn.image.shape == (48, 64, 3)  # same size as the real pictures
    assert src.lost_count == 1
    src.close()
    assert src.read() is None
    server.close()


def test_pictures_come_back_after_the_bridge_restarts():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(2)
    port = server.getsockname()[1]

    def serve():
        conn, _ = server.accept()
        conn.close()  # first bridge dies at once
        conn, _ = server.accept()  # the program reconnects
        for _ in range(30):
            try:
                conn.sendall(encode(_red(), 90))
            except OSError:
                return
            time.sleep(0.05)

    threading.Thread(target=serve, daemon=True).start()
    src = NetCameraSource("127.0.0.1", port)
    real = None
    t = time.monotonic()
    while time.monotonic() - t < 6.0:
        f = src.read()
        if f is not None and f.image[:, :, 2].mean() > 150:
            real = f
            break
    assert real is not None
    src.close()
    server.close()


def test_no_bridge_gives_a_clear_message():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now
    with pytest.raises(RuntimeError, match="camera_bridge"):
        NetCameraSource("127.0.0.1", port, timeout_s=1.0)


def test_camera_watch_notices_black_frozen_and_missing_pictures():
    from camera_bridge import CameraWatch

    rng = np.random.default_rng(0)
    w = CameraWatch()
    live = [rng.integers(50, 200, (480, 640, 3), dtype=np.uint8) for _ in range(3)]
    assert all(w.check(img, t) for t, img in enumerate(live))
    black = np.zeros((480, 640, 3), np.uint8)
    assert not w.check(black, 10.0) and w.why == "black picture"
    assert not w.broken(10.5)
    assert not w.check(black, 11.1) and w.broken(11.1)
    w = CameraWatch()
    still = live[0]
    w.check(still, 0.0)
    assert not w.check(still.copy(), 0.1) and w.why == "frozen picture"
    w = CameraWatch()
    assert not w.check(None, 0.0) and w.why == "no picture"


def test_jetson_sender_speaks_the_same_format():
    import importlib.util

    p = Path(__file__).resolve().parents[2] / "tools" / "jetson" / "camera_sender.py"
    spec = importlib.util.spec_from_file_location("camera_sender", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from companion.io.net_camera import HEADER

    assert mod.HEADER.format == HEADER.format
    w = mod.Watch()
    assert not w.check(np.zeros((48, 64, 3), np.uint8), 0.0) and w.why == "black picture"


def test_a_picture_arriving_slowly_over_wifi_is_still_read_whole():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    msg = encode(_red(240, 320), 95)

    def serve():
        conn, _ = server.accept()
        half = len(msg) // 2
        conn.sendall(msg[:half])
        time.sleep(1.5)  # slow Wi-Fi: the picture is stuck halfway for 1.5 s
        conn.sendall(msg[half:])
        conn.sendall(msg)  # and the next one comes through normally
        time.sleep(1.0)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    src = NetCameraSource("127.0.0.1", port)
    real = []
    t = time.monotonic()
    while len(real) < 2 and time.monotonic() - t < 5.0:
        f = src.read()
        if f is not None and f.image.shape == (240, 320, 3) and f.image[:, :, 2].mean() > 150:
            real.append(f)
    assert len(real) == 2  # both pictures whole, the stream stayed in step
    src.close()
    server.close()
