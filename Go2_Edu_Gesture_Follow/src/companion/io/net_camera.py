"""Camera bridge: send camera pictures from Windows to WSL over TCP (localhost).

Why: USB cameras (laptop webcam, RealSense) only work in Windows (.venv-win), but the
robot connection (DDS) only works in WSL (.venv-wsl). apps/camera_bridge.py runs in
Windows and serves the pictures; NetCameraSource reads them in WSL (`--source net:5005`).

Wire format, one message per picture: 4-byte big-endian length, then a JPEG.
"""

from __future__ import annotations

import logging
import socket
import struct
import threading
import time

import cv2
import numpy as np

from companion.interfaces import Frame

log = logging.getLogger(__name__)

HEADER = struct.Struct(">I")
MAX_JPEG = 20_000_000


def encode(image: np.ndarray, quality: int = 80) -> bytes:
    """BGR image -> one wire message (length + JPEG)."""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode the picture as JPEG")
    data = buf.tobytes()
    return HEADER.pack(len(data)) + data


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks, got = [], 0
    while got < n:
        part = sock.recv(min(n - got, 1 << 20))
        if not part:
            return None  # the other side closed
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def read_message(sock: socket.socket) -> np.ndarray | None:
    """Read one picture from the socket. None = connection closed."""
    head = _recv_exact(sock, HEADER.size)
    if head is None:
        return None
    (n,) = HEADER.unpack(head)
    if n <= 0 or n > MAX_JPEG:
        raise ValueError(f"bad picture size {n}")
    data = _recv_exact(sock, n)
    if data is None:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def parse_net_spec(spec: str) -> tuple[str, int]:
    """'net:5005' -> ('127.0.0.1', 5005); 'net:host:5005' -> ('host', 5005)."""
    parts = spec.split(":")
    if parts[0] != "net" or len(parts) not in (2, 3):
        raise ValueError(f"{spec!r}: use net:<port> or net:<host>:<port>, e.g. net:5005")
    host = parts[1] if len(parts) == 3 else "127.0.0.1"
    try:
        port = int(parts[-1])
    except ValueError:
        raise ValueError(f"{spec!r}: the port must be a number, e.g. net:5005") from None
    return host, port


NO_PICTURE_S = 1.0  # after this long without a picture, show a warning picture instead
WARNING_EVERY_S = 0.2
STALL_S = 5.0  # no bytes at all for this long (e.g. Wi-Fi gone): reconnect


def warning_frame(text: str, width: int = 640, height: int = 480) -> np.ndarray:
    """A dark picture with a red message: no person can be seen in it, so the robot stops."""
    img = np.full((height, width, 3), 25, np.uint8)
    y = height // 2 - 20
    for line in text.split("\n"):
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 230), 2)
        y += 34
    return img


class NetCameraSource:
    """Reads pictures sent by apps/camera_bridge.py. Keeps only the newest picture.

    If pictures stop (camera unplugged, bridge closed), read() does not freeze: after
    NO_PICTURE_S it returns warning pictures (nobody in them, so the robot stops), while a
    background thread keeps reconnecting to the bridge. Pictures resume by themselves.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5005, timeout_s: float = 5.0) -> None:
        self.host, self.port = host, port
        try:
            self.sock: socket.socket | None = socket.create_connection((host, port), timeout_s)
        except OSError as e:
            where = (
                f"in Windows: python apps/camera_bridge.py --source webcam:3 --port {port}"
                if host in ("127.0.0.1", "localhost")
                else f"on the Jetson ({host}): python3 camera_sender.py --device 4"
            )
            raise RuntimeError(f"no camera bridge at {host}:{port} ({e}). Start it first {where}") from None
        self.sock.settimeout(STALL_S)
        self._latest: Frame | None = None
        self._last_picture = time.monotonic()
        self._last_warning = 0.0
        self._size = (640, 480)
        self._new = threading.Condition()
        self._closed = False
        self.lost_count = 0  # how many times pictures stopped (for the log)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _reconnect(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        while not self._closed:
            try:
                self.sock = socket.create_connection((self.host, self.port), timeout=2.0)
                self.sock.settimeout(STALL_S)
                log.warning("camera bridge: connected again")
                return
            except OSError:
                time.sleep(1.0)

    def _loop(self) -> None:
        while not self._closed:
            if self.sock is None:
                self._reconnect()
                continue
            try:
                img = read_message(self.sock)
            except socket.timeout:
                # Nothing for STALL_S (or a picture stuck halfway): the stream may be out of
                # step, so start a fresh connection. read() shows the warning meanwhile.
                log.warning("camera bridge: stalled for %.0f s, reconnecting", STALL_S)
                self._reconnect()
                continue
            except (OSError, ValueError) as e:
                log.warning("camera bridge: %s", e)
                img = None
            if img is None:  # bridge closed or broken message: reconnect
                if not self._closed:
                    log.warning("camera bridge: connection lost, reconnecting")
                    self._reconnect()
                continue
            with self._new:
                self._latest = Frame(img, time.monotonic())
                self._last_picture = self._latest.t
                self._size = (img.shape[1], img.shape[0])
                self._new.notify_all()

    def read(self) -> Frame | None:
        """The next picture, or a warning picture if none came for NO_PICTURE_S.
        None only after close()."""
        with self._new:
            while self._latest is None and not self._closed:
                now = time.monotonic()
                if now - self._last_picture >= NO_PICTURE_S and now - self._last_warning >= WARNING_EVERY_S:
                    if self._last_warning < self._last_picture:
                        self.lost_count += 1
                        log.warning("camera bridge: no pictures for %.1f s", now - self._last_picture)
                    self._last_warning = now
                    gone = now - self._last_picture
                    msg = (f"NO CAMERA PICTURES for {gone:.0f} s\n"
                           "check the RealSense USB cable\nand the camera_bridge window")
                    return Frame(warning_frame(msg, *self._size), now)
                self._new.wait(timeout=0.1)
            if self._closed and self._latest is None:
                return None
            frame, self._latest = self._latest, None
        return frame

    def close(self) -> None:
        with self._new:
            self._closed = True
            self._new.notify_all()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
