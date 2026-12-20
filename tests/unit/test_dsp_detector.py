"""Unit tests for the stateful multi-feature DSP snap detector."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from snapslide.core.config import DetectorConfig
from snapslide.detection.dsp import DSPSnapDetector

_FIXTURE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_fixtures.py"
_spec = importlib.util.spec_from_file_location("generate_fixtures", _FIXTURE_SCRIPT)
assert _spec is not None and _spec.loader is not None
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)


def _run_stream(
    audio: np.ndarray,
    sample_rate: int,
    *,
    chunk_size: int = 256,
    config: DetectorConfig | None = None,
    include_rejected: bool = False,
) -> list:
    detector = DSPSnapDetector(config)
    hits = []
    for start in range(0, audio.shape[0], chunk_size):
        chunk = audio[start : start + chunk_size]
        ts_ns = round(((start + chunk.shape[0]) / sample_rate) * 1_000_000_000)
        hits.extend(
            detector.process_chunk(chunk, sample_rate, ts_ns, include_rejected=include_rejected)
        )
    return hits


def _place(base: np.ndarray, event: np.ndarray, t_s: float, sr: int) -> None:
    idx = round(t_s * sr)
    end = min(base.shape[0], idx + event.shape[0])
    base[idx:end] = np.clip(base[idx:end] + event[: end - idx], -1.0, 1.0)


@pytest.mark.parametrize("sample_rate", [44100, 48000])
@pytest.mark.parametrize("chunk_size", [128, 256, 1024])
def test_detects_clean_snaps_across_rates_and_chunk_sizes(
    sample_rate: int, chunk_size: int
) -> None:
    audio = _gen.make_noise_floor(3.0, sample_rate, seed=1)
    _place(audio, _gen.make_snap_event(sample_rate, peak_amp=0.55, seed=10), 0.8, sample_rate)
    _place(audio, _gen.make_snap_event(sample_rate, peak_amp=0.50, seed=11), 1.9, sample_rate)

    hits = _run_stream(audio, sample_rate, chunk_size=chunk_size)
    assert len(hits) == 2
    assert all(h.accepted and 0.0 < h.confidence <= 1.0 for h in hits)


def test_detects_quiet_and_reverb_snaps() -> None:
    sr = 48000
    quiet = _gen.make_noise_floor(2.4, sr, rms=0.0015, seed=2)
    _place(quiet, _gen.make_snap_event(sr, peak_amp=0.14, seed=20), 1.0, sr)
    assert len(_run_stream(quiet, sr)) == 1

    reverb = _gen.make_noise_floor(2.4, sr, rms=0.002, seed=3)
    _place(
        reverb,
        _gen.make_snap_event(sr, peak_amp=0.50, decay_tau_s=0.009, reverb=True, seed=30),
        1.0,
        sr,
    )
    assert len(_run_stream(reverb, sr)) == 1


def test_rejects_silence_noise_thud_speech_applause_and_clipping() -> None:
    sr = 48000

    assert len(_run_stream(np.zeros(2 * sr, dtype=np.float32), sr)) == 0
    assert (
        len(_run_stream(_gen.make_noise_floor(3.0, sr, rms=0.015, hum_amp=0.01, seed=4), sr)) == 0
    )

    thud = _gen.make_noise_floor(2.5, sr, seed=5)
    _place(thud, _gen.make_desk_thud(sr, seed=50), 0.9, sr)
    assert len(_run_stream(thud, sr)) == 0

    speech = _gen.make_noise_floor(2.8, sr, seed=6)
    _place(speech, _gen.make_speech_burst(sr, seed=60), 0.8, sr)
    assert len(_run_stream(speech, sr)) == 0

    applause = _gen.make_noise_floor(3.0, sr, seed=7)
    _place(applause, _gen.make_applause_train(sr, duration_s=1.5, seed=70), 0.7, sr)
    assert len(_run_stream(applause, sr)) == 0

    bump = _gen.make_noise_floor(2.4, sr, seed=8)
    _place(bump, _gen.make_clipped_bump(sr, seed=80), 1.0, sr)
    rejected = _run_stream(bump, sr, include_rejected=True)
    assert all(not r.accepted for r in rejected)


def test_reset_and_sample_rate_switch() -> None:
    det = DSPSnapDetector()
    audio_48 = _gen.make_noise_floor(0.5, 48000, seed=1)
    det.process_chunk(audio_48, 48000, 500_000_000)
    assert det.noise_floor_rms > 0.0
    det.reset()
    assert det.noise_floor_rms == 0.0

    audio_44 = _gen.make_noise_floor(0.5, 44100, seed=2)
    det.process_chunk(audio_44, 44100, 500_000_000)
    assert det.noise_floor_rms > 0.0
