"""Spacing of requests to the same host."""

from __future__ import annotations

import pytest

from portfolio_analyzer.prices.http import HostThrottle


class Clock:
    """A clock that only moves when something sleeps or the test advances it."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_the_second_call_to_a_host_waits_for_the_interval() -> None:
    clock = Clock()
    throttle = HostThrottle(0.5, clock, clock.sleep)
    throttle.wait("https://a.test/x")
    assert clock.slept == []  # nothing before the first call
    clock.now += 0.2
    throttle.wait("https://a.test/y")
    assert clock.slept == [pytest.approx(0.3)]  # only what is left of the interval


def test_no_wait_when_enough_time_has_passed() -> None:
    clock = Clock()
    throttle = HostThrottle(0.5, clock, clock.sleep)
    throttle.wait("https://a.test/x")
    clock.now += 2
    throttle.wait("https://a.test/x")
    assert clock.slept == []


def test_hosts_are_independent() -> None:
    clock = Clock()
    throttle = HostThrottle(0.5, clock, clock.sleep)
    throttle.wait("https://a.test/x")
    throttle.wait("https://b.test/x")
    assert clock.slept == []
    throttle.wait("https://a.test/z")
    assert clock.slept == [0.5]
