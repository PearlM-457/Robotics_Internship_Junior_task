"""MockRobot records every call."""

from companion.interfaces import VelocityCmd
from companion.io.robots import MockRobot


def test_mock_records_calls_with_time(clock):
    robot = MockRobot(clock=clock)
    robot.stand()
    clock.advance(0.1)
    robot.send(VelocityCmd(0.2, 0.0, 0.1, t=0.1))
    clock.advance(0.1)
    robot.stop()
    robot.sit()

    assert robot.actions() == ["stand", "send", "stop", "sit"]
    assert robot.sent() == [VelocityCmd(0.2, 0.0, 0.1, t=0.1)]
    assert [round(e.t, 3) for e in robot.events] == [0.0, 0.1, 0.2, 0.2]
