"""Unit tests for clock helpers and immutable event models."""

from __future__ import annotations

import pytest

from snapslide.core.clock import FakeClock, SystemClock, ms_to_ns, ns_to_ms


def test_fake_clock_advances_deterministically() -> None:
    clk = FakeClock(start_ns=1_000_000)
    assert clk.monotonic_ns() == 1_000_000
    assert clk.advance_ms(25.5) == 26_500_000
    assert clk.advance_s(1.0) == 1_026_500_000
    assert ns_to_ms(ms_to_ns(123.0)) == pytest.approx(123.0)


def test_fake_clock_rejects_negative_advance() -> None:
    clk = FakeClock()
    with pytest.raises(ValueError):
        clk.advance_ms(-1.0)


def test_system_clock_is_monotonic() -> None:
    clk = SystemClock()
    t1 = clk.monotonic_ns()
    t2 = clk.monotonic_ns()
    assert t2 >= t1
