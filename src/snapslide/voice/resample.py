"""Stateful streaming resampler converting native float32 audio to 16 kHz int16 PCM."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfilt

TARGET_SAMPLE_RATE = 16000


class StreamingPCM16Resampler:
    """Phase-continuous mono float32 -> int16 PCM resampler with anti-aliasing filter."""

    def __init__(self, target_rate: int = TARGET_SAMPLE_RATE) -> None:
        if target_rate <= 0:
            raise ValueError("target_rate must be positive")
        self._target_rate = target_rate
        self._input_rate: int | None = None
        self._step: float = 1.0
        self._phase: float = 0.0
        self._prev_sample: float | None = None
        self._sos: npt.NDArray[np.float64] | None = None
        self._zi: npt.NDArray[np.float64] | None = None

    @property
    def target_rate(self) -> int:
        return self._target_rate

    def _configure(self, input_rate: int) -> None:
        if input_rate <= 0:
            raise ValueError("input_rate must be positive")
        self._input_rate = input_rate
        self._step = input_rate / self._target_rate
        self._phase = 0.0
        self._prev_sample = None
        if input_rate > self._target_rate:
            cutoff_hz = min(self._target_rate * 0.45, input_rate * 0.45)
            sos = butter(4, cutoff_hz, btype="low", fs=input_rate, output="sos")
            self._sos = np.asarray(sos, dtype=np.float64)
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        else:
            self._sos = None
            self._zi = None

    def reset(self) -> None:
        """Reset filter state and resampling phase."""
        if self._input_rate is not None:
            self._configure(self._input_rate)
        else:
            self._phase = 0.0
            self._prev_sample = None

    def process(self, chunk: npt.NDArray[np.float32], input_rate: int) -> bytes:
        """Resample a contiguous mono float32 chunk and return little-endian int16 PCM bytes."""
        if chunk.size == 0:
            return b""
        if self._input_rate != input_rate:
            self._configure(input_rate)

        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)

        if self._input_rate == self._target_rate:
            pcm = np.clip(mono * 32767.0, -32768.0, 32767.0).astype("<i2")
            return bytes(pcm.tobytes())

        if self._sos is not None and self._zi is not None:
            filtered, zi = sosfilt(self._sos, mono.astype(np.float64), zi=self._zi)
            self._zi = np.asarray(zi, dtype=np.float64)
            samples = np.asarray(filtered, dtype=np.float64)
        else:
            samples = mono.astype(np.float64)

        if self._prev_sample is None:
            ext = samples
            start_pos = self._phase
        else:
            ext = np.concatenate(([self._prev_sample], samples))
            start_pos = 1.0 + self._phase

        n_samples = samples.shape[0]
        last_idx = float(ext.shape[0] - 1)
        if start_pos > last_idx:
            self._phase = self._phase - n_samples
            self._prev_sample = float(samples[-1])
            return b""

        count = int(np.floor((last_idx - start_pos) / self._step)) + 1
        positions = start_pos + np.arange(count, dtype=np.float64) * self._step
        idx0 = np.floor(positions).astype(np.int64)
        frac = positions - idx0
        idx1 = np.minimum(idx0 + 1, ext.shape[0] - 1)
        out = ext[idx0] * (1.0 - frac) + ext[idx1] * frac

        next_pos = start_pos + count * self._step
        self._phase = (next_pos - (1.0 if self._prev_sample is not None else 0.0)) - n_samples
        self._prev_sample = float(samples[-1])

        pcm = np.clip(out * 32767.0, -32768.0, 32767.0).astype("<i2")
        return bytes(pcm.tobytes())
