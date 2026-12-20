"""Unit tests for the 3-step guided room calibration calculator."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from snapslide.audio.calibration import compute_calibration
from snapslide.core.config import DetectorConfig

_FIXTURE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_fixtures.py"
_spec = importlib.util.spec_from_file_location("generate_fixtures", _FIXTURE_SCRIPT)
assert _spec is not None and _spec.loader is not None
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)


def _place(base: np.ndarray, ev: np.ndarray, t_s: float, sr: int) -> None:
    idx = round(t_s * sr)
    end = min(base.shape[0], idx + ev.shape[0])
    base[idx:end] = np.clip(base[idx:end] + ev[: end - idx], -1.0, 1.0)


def test_calibration_learns_from_sample_snaps() -> None:
    sr = 48000
    ambient = _gen.make_noise_floor(3.0, sr, rms=0.002, seed=1)
    snaps = _gen.make_noise_floor(4.5, sr, rms=0.002, seed=2)
    for i, t_s in enumerate((0.8, 1.9, 3.0)):
        _place(snaps, _gen.make_snap_event(sr, peak_amp=0.42, seed=10 + i), t_s, sr)
    negatives = _gen.make_noise_floor(4.0, sr, rms=0.002, seed=3)
    _place(negatives, _gen.make_speech_burst(sr, seed=20), 0.8, sr)
    _place(negatives, _gen.make_desk_thud(sr, seed=21), 2.2, sr)

    summary = compute_calibration(
        ambient_audio=ambient,
        snap_audio=snaps,
        negative_audio=negatives,
        sample_rate=sr,
    )
    assert summary.snap_count == 3
    assert summary.negative_false_accepts == 0
    assert summary.ambient_clipped is False
    assert 12.0 <= summary.recommended_config.min_snr_db <= 32.0


def test_calibration_warns_when_no_snaps_captured() -> None:
    sr = 48000
    base = DetectorConfig(min_snr_db=20.0)
    ambient = _gen.make_noise_floor(2.0, sr, rms=0.002, seed=1)
    silence = _gen.make_noise_floor(2.0, sr, rms=0.002, seed=2)

    summary = compute_calibration(
        ambient_audio=ambient,
        snap_audio=silence,
        negative_audio=silence,
        sample_rate=sr,
        base_config=base,
    )
    assert summary.snap_count == 0
    assert summary.recommended_config.min_snr_db == base.min_snr_db
    assert any("Only 0 clear snap" in w for w in summary.warnings)


def test_calibration_warns_on_clipping_and_tightens_on_false_accept() -> None:
    sr = 48000
    ambient = np.full(sr, 0.999, dtype=np.float32)
    snaps = _gen.make_noise_floor(3.0, sr, rms=0.002, seed=2)
    _place(snaps, _gen.make_snap_event(sr, peak_amp=0.5, seed=10), 0.8, sr)
    _place(snaps, _gen.make_snap_event(sr, peak_amp=0.5, seed=11), 1.9, sr)
    # Put a crisp snap inside negative audio to force tightening path.
    negatives = _gen.make_noise_floor(2.5, sr, rms=0.002, seed=3)
    _place(negatives, _gen.make_snap_event(sr, peak_amp=0.5, seed=12), 1.0, sr)

    summary = compute_calibration(
        ambient_audio=ambient,
        snap_audio=snaps,
        negative_audio=negatives,
        sample_rate=sr,
    )
    assert summary.ambient_clipped is True
    assert summary.negative_false_accepts >= 1
    assert any("tightened" in w for w in summary.warnings)
