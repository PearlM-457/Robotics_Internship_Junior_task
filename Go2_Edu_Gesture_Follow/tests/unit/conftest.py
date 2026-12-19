"""Shared test helpers."""

import pytest

from companion.config import SafetyConfig


class FakeClock:
    """A clock the test controls: time only moves when the test calls advance()/set()."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt

    def set(self, t: float) -> None:
        self.now = t


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def limits() -> SafetyConfig:
    """Fixed limits for tests, equal to configs/safety.yaml today but independent of it."""
    return SafetyConfig(
        vx_max=0.4,
        vy_max=0.3,
        vyaw_max=0.6,
        v_total_max=0.4,
        watchdog_s=0.5,
        min_distance_m=0.5,
        lost_target_stop_s=1.0,
        back_off_max=0.2,
        tricks_min_distance_m=1.5,
        tricks_on_real_robot=False,
        search_vyaw_max=0.3,
        search_max_s=8.0,
    )
