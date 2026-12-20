"""Unit tests for numerically safe acoustic feature extractors."""

from __future__ import annotations

import numpy as np
import pytest

from snapslide.detection.features import (
    compute_confidence,
    crest_factor,
    hf_lf_energy_ratio,
    is_clipped,
    onset_ratio,
    peak_abs,
    rms_energy,
    snr_db,
)


def test_empty_and_zero_arrays_are_safe() -> None:
    empty = np.empty(0, dtype=np.float32)
    zeros = np.zeros(128, dtype=np.float32)
    assert rms_energy(empty) == 0.0
    assert peak_abs(empty) == 0.0
    assert crest_factor(zeros) == 0.0
    assert snr_db(0.0, 0.01) == -120.0
    assert onset_ratio(0.0, 0.01) == 0.0
    assert is_clipped(zeros) is False


def test_crest_factor_distinguishes_impulse_from_sine() -> None:
    t = np.linspace(0, 1, 1000, endpoint=False, dtype=np.float32)
    sine = np.sin(2.0 * np.pi * 10.0 * t)
    impulse = np.zeros(1000, dtype=np.float32)
    impulse[100] = 1.0
    assert crest_factor(sine) == pytest.approx(np.sqrt(2.0), rel=0.02)
    assert crest_factor(impulse) > 20.0


def test_hf_lf_ratio_and_clipping() -> None:
    high = np.full(100, 0.5, dtype=np.float32)
    low = np.full(100, 0.1, dtype=np.float32)
    assert hf_lf_energy_ratio(high, low) == pytest.approx(25.0, rel=0.01)
    assert is_clipped(np.array([0.1, -0.995], dtype=np.float32)) is True


def test_confidence_is_bounded() -> None:
    score = compute_confidence(
        measured_snr_db=45.0,
        min_snr_db=19.0,
        measured_crest=15.0,
        min_crest=4.2,
        measured_hf_lf=50.0,
        min_hf_lf=2.2,
        decay_ms=5.0,
        max_decay_ms=70.0,
    )
    assert 0.0 <= score <= 1.0
