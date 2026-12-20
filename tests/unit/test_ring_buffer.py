"""Unit tests for the lock-free SPSC ring buffer."""

from __future__ import annotations

import numpy as np
import pytest

from snapslide.audio.ring_buffer import SPSCRingBuffer


def test_ring_buffer_invalid_capacity() -> None:
    with pytest.raises(ValueError):
        SPSCRingBuffer(1)


def test_ring_buffer_write_read_wraparound() -> None:
    rb = SPSCRingBuffer(8)
    assert rb.available_read() == 0
    assert rb.available_write() == 8

    a = np.arange(6, dtype=np.float32)
    assert rb.write(a) == 6
    assert np.array_equal(rb.read(4), a[:4])
    assert rb.available_read() == 2

    # Force wrap-around past index 8.
    b = np.arange(10, 16, dtype=np.float32)
    assert rb.write(b) == 6
    assert rb.available_read() == 8
    out = rb.read(8)
    expected = np.concatenate([a[4:], b])
    assert np.array_equal(out, expected)
    assert rb.available_read() == 0


def test_ring_buffer_drop_newest_on_overflow() -> None:
    rb = SPSCRingBuffer(4)
    first = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    second = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    assert rb.write(first) == 3
    assert rb.write(second) == 1
    assert rb.dropped_frames == 2
    assert np.array_equal(rb.read(10), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    # Full drop when zero free space.
    assert rb.write(np.arange(4, dtype=np.float32)) == 4
    assert rb.write(np.arange(3, dtype=np.float32)) == 0
    assert rb.dropped_frames == 5


def test_ring_buffer_clear_and_edge_reads() -> None:
    rb = SPSCRingBuffer(8)
    rb.write(np.array([1.0, 2.0], dtype=np.float32))
    assert rb.read(0).size == 0
    rb.clear()
    assert rb.available_read() == 0
    assert rb.dropped_frames == 0
    assert rb.read(5).size == 0
