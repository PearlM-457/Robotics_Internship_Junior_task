"""Interface messages are immutable, so they are safe to share between threads."""

import dataclasses

import pytest

from companion.interfaces import Command, Person, VelocityCmd


def test_messages_are_frozen():
    cmd = VelocityCmd(vx=0.1, vy=0.0, vyaw=0.0, t=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cmd.vx = 2.0  # type: ignore[misc]


def test_fields_in_contract_order():
    assert [f.name for f in dataclasses.fields(Person)] == [
        "x",
        "y",
        "heading",
        "confidence",
        "track_id",
        "t",
    ]
    assert [f.name for f in dataclasses.fields(Command)] == ["name", "t"]
    assert [f.name for f in dataclasses.fields(VelocityCmd)] == ["vx", "vy", "vyaw", "t"]
