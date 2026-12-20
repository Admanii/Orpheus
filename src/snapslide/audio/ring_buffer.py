"""Lock-free single-producer single-consumer (SPSC) float32 audio ring buffer."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


class SPSCRingBuffer:
    """Fixed-capacity SPSC ring buffer using a drop-newest overflow policy.

    The producer thread only mutates `_write_pos` and `_dropped_frames`; the
    consumer thread only mutates `_read_pos`. No locks or heap allocations occur
    inside `write()`.
    """

    def __init__(self, capacity_frames: int) -> None:
        if capacity_frames < 2:
            raise ValueError("capacity_frames must be at least 2")
        self._capacity = int(capacity_frames)
        self._buffer: npt.NDArray[np.float32] = np.zeros(self._capacity, dtype=np.float32)
        # Monotonically increasing absolute frame counters (avoids full/empty ambiguity).
        self._write_pos = 0
        self._read_pos = 0
        self._dropped_frames = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def available_read(self) -> int:
        return max(0, self._write_pos - self._read_pos)

    def available_write(self) -> int:
        return max(0, self._capacity - (self._write_pos - self._read_pos))

    def clear(self) -> None:
        """Reset buffer indices (call only when stream is stopped or from consumer)."""
        self._read_pos = self._write_pos
        self._dropped_frames = 0

    def write(self, samples: npt.NDArray[np.float32]) -> int:
        """Write 1-D float32 samples into the ring buffer without allocating.

        If the buffer lacks space, excess newest samples are dropped and counted.
        Returns the number of frames accepted.
        """
        n_in = samples.shape[0]
        if n_in == 0:
            return 0

        free = self._capacity - (self._write_pos - self._read_pos)
        if free <= 0:
            self._dropped_frames += n_in
            return 0

        to_write = n_in if n_in <= free else free
        if to_write < n_in:
            self._dropped_frames += n_in - to_write

        start = self._write_pos % self._capacity
        first = min(to_write, self._capacity - start)
        self._buffer[start : start + first] = samples[:first]
        remaining = to_write - first
        if remaining > 0:
            self._buffer[:remaining] = samples[first : first + remaining]

        self._write_pos += to_write
        return to_write

    def read(self, max_frames: int) -> npt.NDArray[np.float32]:
        """Read up to `max_frames` samples from the ring buffer as a new 1-D array."""
        if max_frames <= 0:
            return np.empty(0, dtype=np.float32)

        avail = self._write_pos - self._read_pos
        if avail <= 0:
            return np.empty(0, dtype=np.float32)

        to_read = avail if avail <= max_frames else max_frames
        out = np.empty(to_read, dtype=np.float32)

        start = self._read_pos % self._capacity
        first = min(to_read, self._capacity - start)
        out[:first] = self._buffer[start : start + first]
        remaining = to_read - first
        if remaining > 0:
            out[first:] = self._buffer[:remaining]

        self._read_pos += to_read
        return out
