"""The triple lock for the real robot (no SDK or robot needed: nothing connects)."""

import pytest

from companion.io.go2 import Go2Robot, arm_go2


def test_wrong_flag(monkeypatch, limits):
    monkeypatch.setenv("GO2_ARMED", "1")
    assert not arm_go2("sim2d", limits, ask=lambda _: "ARM")


def test_env_missing(monkeypatch, limits):
    monkeypatch.delenv("GO2_ARMED", raising=False)
    assert not arm_go2("go2", limits, ask=lambda _: "ARM")


def test_must_type_ARM_exactly(monkeypatch, limits):
    monkeypatch.setenv("GO2_ARMED", "1")
    assert not arm_go2("go2", limits, ask=lambda _: "arm")
    assert not arm_go2("go2", limits, ask=lambda _: "yes")


def test_all_three(monkeypatch, limits, capsys):
    monkeypatch.setenv("GO2_ARMED", "1")
    assert arm_go2("go2", limits, ask=lambda _: "ARM")
    assert "vx <= 0.4" in capsys.readouterr().out  # limits are printed before asking


def test_robot_refuses_without_arming():
    with pytest.raises(PermissionError):
        Go2Robot("eth0", armed=False, dry_run=False)
