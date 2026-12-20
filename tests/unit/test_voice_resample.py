"""Unit tests for streaming float32 -> 16 kHz int16 PCM resampling."""

from __future__ import annotations

import numpy as np
import pytest

from snapslide.voice.resample import TARGET_SAMPLE_RATE, StreamingPCM16Resampler


def test_passthrough_at_16khz() -> None:
    res = StreamingPCM16Resampler(TARGET_SAMPLE_RATE)
    samples = np.array([0.0, 0.5, -0.5, 2.0, -2.0], dtype=np.float32)
    pcm_bytes = res.process(samples, 16000)
    out = np.frombuffer(pcm_bytes, dtype="<i2")
    assert out.shape == (5,)
    assert out[0] == 0
    assert out[3] == 32767
    assert out[4] == -32768


@pytest.mark.parametrize("input_rate", [44100, 48000])
def test_streaming_downsample_rate_and_chunk_independence(input_rate: int) -> None:
    duration_s = 0.5
    n_in = round(input_rate * duration_s)
    t = np.arange(n_in, dtype=np.float32) / input_rate
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    chunked_res = StreamingPCM16Resampler(TARGET_SAMPLE_RATE)
    chunk_parts: list[bytes] = []
    for start in range(0, n_in, 256):
        chunk_parts.append(chunked_res.process(tone[start : start + 256], input_rate))
    chunked = np.frombuffer(b"".join(chunk_parts), dtype="<i2")

    expected = round(duration_s * TARGET_SAMPLE_RATE)
    assert abs(chunked.shape[0] - expected) <= 2

    # Tone amplitude survives downsampling cleanly.
    rms = float(np.sqrt(np.mean(np.square(chunked.astype(np.float64) / 32767.0))))
    assert 0.15 < rms < 0.25


def test_empty_chunk_and_reset() -> None:
    res = StreamingPCM16Resampler(TARGET_SAMPLE_RATE)
    assert res.process(np.empty(0, dtype=np.float32), 48000) == b""
    res.reset()
    assert res.target_rate == 16000
