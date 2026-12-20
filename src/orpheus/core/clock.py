"""Injected monotonic clock interface for deterministic timing and tests."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """Monotonic clock returning nanoseconds."""

    def monotonic_ns(self) -> int:
        """Return current monotonic timestamp in nanoseconds."""
        ...


class SystemClock:
    """Production monotonic clock backed by `time.monotonic_ns`."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()


class FakeClock:
    """Deterministic clock for unit and integration tests."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now_ns = start_ns

    def monotonic_ns(self) -> int:
        return self._now_ns

    def advance_ms(self, ms: float) -> int:
        """Advance clock by `ms` milliseconds and return new timestamp."""
        delta_ns = round(ms * 1_000_000)
        if delta_ns < 0:
            raise ValueError("Cannot advance monotonic clock backwards.")
        self._now_ns += delta_ns
        return self._now_ns

    def advance_s(self, seconds: float) -> int:
        """Advance clock by `seconds` and return new timestamp."""
        return self.advance_ms(seconds * 1000.0)


def ns_to_ms(ns: int) -> float:
    """Convert nanoseconds to milliseconds."""
    return ns / 1_000_000.0


def ms_to_ns(ms: float) -> int:
    """Convert milliseconds to integer nanoseconds."""
    return round(ms * 1_000_000)
