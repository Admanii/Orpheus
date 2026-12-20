"""Numerically safe acoustic feature extractors for finger-snap detection."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

EPS = 1e-12


def rms_energy(samples: npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> float:
    """Compute root-mean-square amplitude, returning 0.0 for empty inputs."""
    if samples.size == 0:
        return 0.0
    arr = samples.astype(np.float64, copy=False)
    mean_sq = float(np.mean(arr * arr))
    return math.sqrt(max(0.0, mean_sq))


def band_energy(samples: npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> float:
    """Compute mean-square energy for a signal segment."""
    if samples.size == 0:
        return 0.0
    arr = samples.astype(np.float64, copy=False)
    return max(0.0, float(np.mean(arr * arr)))


def peak_abs(samples: npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> float:
    """Compute maximum absolute amplitude."""
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples)))


def crest_factor(samples: npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> float:
    """Compute peak-to-RMS ratio (high for crisp impulses, low for speech/noise)."""
    rms = rms_energy(samples)
    if rms <= EPS:
        return 0.0
    return peak_abs(samples) / rms


def snr_db(signal_rms: float, noise_rms: float) -> float:
    """Compute signal-to-noise ratio in decibels."""
    if signal_rms <= EPS:
        return -120.0
    denom = max(noise_rms, 1e-6)
    return 20.0 * math.log10(signal_rms / denom)


def onset_ratio(short_rms: float, baseline_rms: float) -> float:
    """Compute short-window RMS relative to immediately preceding baseline RMS."""
    if short_rms <= EPS:
        return 0.0
    return short_rms / max(baseline_rms, 1e-6)


def hf_lf_energy_ratio(
    high_band: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    low_band: npt.NDArray[np.float32] | npt.NDArray[np.float64],
) -> float:
    """Compute ratio of high-band (snap) energy to low-band (thud/voice) energy."""
    high_e = band_energy(high_band)
    low_e = band_energy(low_band)
    return high_e / (low_e + 1e-9)


def is_clipped(
    samples: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    *,
    threshold: float = 0.99,
) -> bool:
    """Return True if any sample approaches full-scale clipping."""
    return peak_abs(samples) >= threshold


def compute_confidence(
    *,
    measured_snr_db: float,
    min_snr_db: float,
    measured_crest: float,
    min_crest: float,
    measured_hf_lf: float,
    min_hf_lf: float,
    decay_ms: float,
    max_decay_ms: float,
) -> float:
    """Combine feature margins into a bounded [0, 1] confidence score."""
    snr_score = min(1.0, max(0.0, (measured_snr_db - min_snr_db) / 18.0 + 0.35))
    crest_score = min(1.0, max(0.0, (measured_crest - min_crest) / 5.0 + 0.35))
    hf_score = min(
        1.0, max(0.0, math.log10(max(measured_hf_lf / max(min_hf_lf, EPS), 1e-3) + 1.0) / 1.2)
    )
    decay_score = min(1.0, max(0.0, 1.0 - (decay_ms / max(max_decay_ms, 1.0)) * 0.5))
    score = 0.35 * snr_score + 0.25 * crest_score + 0.20 * hf_score + 0.20 * decay_score
    return max(0.0, min(1.0, score))
