"""Laptop side of tools/jetson/lidar_sender.py: the Go2's L1 LiDAR over Wi-Fi.

Points arrive already in the robot frame (x forward, y left, z up from the body centre),
so perception/lidar_people.detect_people() can use them directly (ground_z = -0.32).
"""

from __future__ import annotations

import io
import logging
import socket
import threading
import time

import numpy as np

from companion.io.net_camera import HEADER, _recv_exact

log = logging.getLogger(__name__)
FRESH_S = 0.5  # a scan older than this is not used


def parse_lidar_net(spec: str) -> tuple[str, int]:
    """'192.168.50.170' or '192.168.50.170:5007' -> (host, port)."""
    host, _, port = spec.partition(":")
    if not host:
        raise ValueError(f"{spec!r}: use <jetson-ip>[:port], e.g. 192.168.50.170")
    return host, int(port) if port else 5007


def decode(data: bytes) -> np.ndarray:
    pts = np.load(io.BytesIO(data), allow_pickle=False).astype(np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"bad LiDAR message shape {pts.shape}")
    return pts


class NetLidarSource:
    """Keeps the newest LiDAR scan; reconnects by itself if Wi-Fi drops."""

    def __init__(self, host: str, port: int = 5007, timeout_s: float = 5.0) -> None:
        self.host, self.port = host, port
        try:
            self.sock: socket.socket | None = socket.create_connection((host, port), timeout_s)
        except OSError as e:
            raise RuntimeError(
                f"no LiDAR sender at {host}:{port} ({e}). Start it on the Jetson: "
                "python3 lidar_sender.py (with the venv on)"
            ) from None
        self.sock.settimeout(5.0)
        self._lock = threading.Lock()
        self._pts: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._closed = False
        threading.Thread(target=self._loop, daemon=True).start()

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
                self.sock.settimeout(5.0)
                log.warning("LiDAR: connected again")
                return
            except OSError:
                time.sleep(1.0)

    def _loop(self) -> None:
        while not self._closed:
            if self.sock is None:
                self._reconnect()
                continue
            try:
                head = _recv_exact(self.sock, HEADER.size)
                data = None if head is None else _recv_exact(self.sock, HEADER.unpack(head)[0])
                if data is None:
                    raise OSError("sender closed")
                pts = decode(data)
            except (OSError, ValueError) as e:
                if not self._closed:
                    log.warning("LiDAR: %s, reconnecting", e)
                    self._reconnect()
                continue
            with self._lock:
                self._pts, self._t = pts, time.monotonic()
                self._seq += 1

    def latest(self) -> tuple[int, np.ndarray | None]:
        """(sequence number, points) of the newest scan; points None if older than FRESH_S."""
        with self._lock:
            if self._pts is None or time.monotonic() - self._t > FRESH_S:
                return self._seq, None
            return self._seq, self._pts

    def close(self) -> None:
        self._closed = True
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
