"""Laptop side of tools/jetson/command_relay.py: SportClient-like calls sent over Wi-Fi.

Go2Robot uses this instead of Unitree's SportClient when --interface is
relay:<jetson-ip>:<port>. Only the method names the relay allows are sent. A background
thread sends a heartbeat 10x per second so the relay can stop the robot if we go quiet.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time

log = logging.getLogger(__name__)

ALLOWED = {"Move", "StopMove", "Sit", "RiseSit", "StandUp", "StandDown", "BalanceStand",
           "Heart", "Hello", "Dance1"}  # fmt: skip
HEARTBEAT_S = 0.1


def parse_relay(spec: str) -> tuple[str, int]:
    """'relay:192.168.50.170:5006' -> ('192.168.50.170', 5006); port defaults to 5006."""
    parts = spec.split(":")
    if parts[0] != "relay" or len(parts) not in (2, 3) or not parts[1]:
        raise ValueError(f"{spec!r}: use relay:<jetson-ip>[:port], e.g. relay:192.168.50.170")
    return parts[1], int(parts[2]) if len(parts) == 3 else 5006


class RelayClient:
    """Looks like SportClient to Go2Robot: client.Move(vx, vy, vyaw), client.Sit(), ..."""

    def __init__(self, host: str, port: int = 5006, timeout_s: float = 5.0) -> None:
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout_s)
        except OSError as e:
            raise RuntimeError(
                f"no command relay at {host}:{port} ({e}). Start it on the Jetson first: "
                "python3 command_relay.py --arm"
            ) from None
        self.sock.settimeout(2.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._lock = threading.Lock()
        self._alive = True
        threading.Thread(target=self._heartbeat, daemon=True).start()
        log.warning("command relay connected: %s:%d", host, port)

    def _send(self, msg: dict) -> None:
        data = (json.dumps(msg) + "\n").encode()
        with self._lock:
            try:
                self.sock.sendall(data)
            except OSError as e:  # Wi-Fi gone: the relay's watchdog stops the robot
                if self._alive:
                    log.error("command relay: send failed (%s); the relay will stop the robot", e)
                self._alive = False

    def _heartbeat(self) -> None:
        while self._alive:
            self._send({"m": "ping"})
            time.sleep(HEARTBEAT_S)

    def __getattr__(self, name: str):
        if name not in ALLOWED:
            raise AttributeError(f"the relay does not accept {name}")

        def call(*args) -> int:
            self._send({"m": name, "a": [float(a) for a in args]})
            return 0

        return call

    def SetTimeout(self, *_):  # SportClient API, nothing to do
        pass

    def Init(self):
        pass

    def close(self) -> None:
        self._alive = False
        try:
            self.sock.close()
        except OSError:
            pass
