"""Jetson command relay (dry run) + the laptop's RelayClient."""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from companion.io.relay_client import RelayClient, parse_relay

RELAY = Path(__file__).resolve().parents[2] / "tools" / "jetson" / "command_relay.py"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def relay(tmp_path):
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-u", str(RELAY), "--port", str(port),
                             "--log-dir", str(tmp_path)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield port, proc
    proc.kill()


def _output(proc, wait=0.8):
    time.sleep(wait)
    proc.kill()
    return proc.stdout.read()


def test_parse_relay():
    assert parse_relay("relay:192.168.50.170") == ("192.168.50.170", 5006)
    assert parse_relay("relay:10.0.0.5:7000") == ("10.0.0.5", 7000)
    with pytest.raises(ValueError):
        parse_relay("relay:")


def test_commands_pass_and_speed_is_clipped_by_the_relay(relay):
    port, proc = relay
    c = RelayClient("127.0.0.1", port)
    c.Sit()
    c.Move(2.0, 0.0, 0.0)  # far too fast: the relay must clip it to 0.3
    c.StopMove()
    out = _output(proc)
    assert "Sit" in out and "StopMove" in out
    assert "Move (0.3, 0.0, 0.0)" in out
    assert "[dry run]" in out


def test_unknown_commands_never_leave_the_laptop():
    c = object.__new__(RelayClient)
    with pytest.raises(AttributeError):
        c.SetJointTorque


def test_relay_refuses_commands_outside_its_list(relay):
    port, proc = relay
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall((json.dumps({"m": "Damp", "a": []}) + "\n").encode())
    assert "REFUSED" in _output(proc)


def test_watchdog_stops_a_walking_robot_when_the_laptop_goes_quiet(relay):
    port, proc = relay
    s = socket.create_connection(("127.0.0.1", port))  # raw: no heartbeat
    s.sendall((json.dumps({"m": "Move", "a": [0.1, 0, 0]}) + "\n").encode())
    out = _output(proc, wait=1.2)
    assert "WATCHDOG" in out and "StopMove" in out


def test_disconnect_stops_the_robot(relay):
    port, proc = relay
    c = RelayClient("127.0.0.1", port)
    c.Move(0.1, 0.0, 0.0)
    time.sleep(0.2)
    c.close()
    assert "laptop disconnected" in _output(proc)


def test_fist_lies_down_and_thumb_up_stands_up_through_the_relay(relay):
    from companion.io.go2 import Go2Robot

    port, proc = relay
    robot = Go2Robot(f"relay:127.0.0.1:{port}", armed=True)
    robot.sit()
    robot.stand()
    robot.client.close()
    out = _output(proc)
    assert out.index("StandDown") < out.index("StandUp") < out.index("BalanceStand")
    assert "Sit " not in out


def test_relay_logs_every_command(relay, tmp_path):
    port, proc = relay
    c = RelayClient("127.0.0.1", port)
    c.Move(0.1, 0.0, 0.0)
    c.StopMove()
    _output(proc)
    log = next(tmp_path.glob("relay_*.csv")).read_text()
    assert ",cmd,Move,0.100,0.000,0.000" in log and ",cmd,StopMove," in log


def test_heart_and_hello_reach_the_robot_but_dance_does_not(relay):
    from companion.io.go2 import Go2Robot

    port, proc = relay
    robot = Go2Robot(f"relay:127.0.0.1:{port}", armed=True, tricks_allowed=True)
    robot.trick("heart")
    robot.trick("hello")
    robot.trick("dance")
    robot.client.close()
    out = _output(proc)
    assert "Heart" in out and "Hello" in out and "Dance1" not in out
