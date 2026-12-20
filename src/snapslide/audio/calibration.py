"""Guided 3-step room calibration (ambient noise, sample snaps, hard negatives)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from snapslide.core.config import DetectorConfig
from snapslide.detection.base import DetectionResult
from snapslide.detection.dsp import DSPSnapDetector
from snapslide.detection.features import is_clipped, peak_abs, rms_energy

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Measured acoustic profile and recommended detector configuration."""

    ambient_rms: float
    ambient_peak: float
    ambient_clipped: bool
    snap_count: int
    negative_candidates_seen: int
    negative_false_accepts: int
    warnings: tuple[str, ...]
    recommended_config: DetectorConfig


def _extract_candidates(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    config: DetectorConfig,
    *,
    chunk_frames: int = 256,
) -> list[DetectionResult]:
    det = DSPSnapDetector(config)
    results: list[DetectionResult] = []
    for start in range(0, audio.shape[0], chunk_frames):
        chunk = audio[start : start + chunk_frames]
        ts_ns = round(((start + chunk.shape[0]) / sample_rate) * 1_000_000_000)
        results.extend(det.process_chunk(chunk, sample_rate, ts_ns, include_rejected=True))
    return results


def compute_calibration(
    *,
    ambient_audio: npt.NDArray[np.float32],
    snap_audio: npt.NDArray[np.float32],
    negative_audio: npt.NDArray[np.float32],
    sample_rate: int,
    base_config: DetectorConfig | None = None,
) -> CalibrationSummary:
    """Compute conservative detector thresholds from 3-step calibration audio."""
    base = base_config or DetectorConfig()
    warnings: list[str] = []

    amb_rms = rms_energy(ambient_audio)
    amb_peak = peak_abs(ambient_audio)
    amb_clipped = is_clipped(ambient_audio)
    if amb_clipped:
        warnings.append("Ambient recording clipped; lower microphone gain.")
    elif amb_rms > 0.05:
        warnings.append(
            "Ambient room noise is unusually loud; consider a closer mic or hybrid mode."
        )

    # Use permissive thresholds when discovering the user's sample snaps.
    probe_cfg = base.model_copy(
        update={
            "min_snr_db": 10.0,
            "min_onset_ratio": 3.0,
            "min_crest_factor": 2.2,
            "min_hf_lf_ratio": 0.8,
            "min_peak_abs": max(0.005, base.min_peak_abs * 0.4),
            "max_decay_ms": max(base.max_decay_ms, 120.0),
            "reject_clipped": False,
        }
    )
    snap_candidates = [
        c
        for c in _extract_candidates(snap_audio, sample_rate, probe_cfg)
        if c.metrics.decay_ms is not None and not c.metrics.clipped
    ]

    if len(snap_candidates) < 2:
        warnings.append(
            f"Only {len(snap_candidates)} clear snap(s) captured; keeping conservative defaults."
        )
        recommended = base.model_copy()
    else:
        snrs = [c.metrics.snr_db for c in snap_candidates]
        onsets = [c.metrics.onset_ratio for c in snap_candidates]
        crests = [c.metrics.crest_factor for c in snap_candidates]
        hflfs = [c.metrics.hf_lf_ratio for c in snap_candidates]
        decays = [
            float(c.metrics.decay_ms) for c in snap_candidates if c.metrics.decay_ms is not None
        ]
        peaks = [c.metrics.peak_abs for c in snap_candidates]

        min_snap_snr = min(snrs)
        min_snap_onset = min(onsets)
        min_snap_crest = min(crests)
        min_snap_hflf = min(hflfs)
        max_snap_decay = max(decays) if decays else base.max_decay_ms
        min_snap_peak = min(peaks)

        recommended = base.model_copy(
            update={
                "min_snr_db": round(max(12.0, min(32.0, min_snap_snr - 6.0)), 1),
                "min_onset_ratio": round(max(3.5, min(25.0, min_snap_onset * 0.55)), 2),
                "min_crest_factor": round(max(2.6, min(8.0, min_snap_crest * 0.78)), 2),
                "min_hf_lf_ratio": round(max(1.2, min(12.0, min_snap_hflf * 0.55)), 2),
                "max_decay_ms": round(max(45.0, min(150.0, max_snap_decay * 1.6 + 10.0)), 1),
                "min_peak_abs": round(max(0.006, min(0.25, min_snap_peak * 0.45)), 4),
            }
        )

    # Hard-negative sanity check: tighten if negative sounds slipped through.
    neg_all = _extract_candidates(negative_audio, sample_rate, recommended)
    neg_accepted = [c for c in neg_all if c.accepted]
    if neg_accepted:
        max_neg_snr = max(c.metrics.snr_db for c in neg_accepted)
        max_neg_hflf = max(c.metrics.hf_lf_ratio for c in neg_accepted)
        tightened_snr = max(recommended.min_snr_db, min(40.0, math.ceil(max_neg_snr + 2.0)))
        tightened_hflf = max(recommended.min_hf_lf_ratio, min(25.0, round(max_neg_hflf * 1.15, 2)))
        if snap_candidates:
            snap_min_snr = min(c.metrics.snr_db for c in snap_candidates)
            if tightened_snr < snap_min_snr:
                recommended = recommended.model_copy(update={"min_snr_db": tightened_snr})
            else:
                recommended = recommended.model_copy(update={"min_hf_lf_ratio": tightened_hflf})
        else:
            recommended = recommended.model_copy(update={"min_snr_db": tightened_snr})
        warnings.append(
            f"{len(neg_accepted)} hard-negative sound(s) triggered initial thresholds; "
            "thresholds tightened automatically."
        )

    return CalibrationSummary(
        ambient_rms=amb_rms,
        ambient_peak=amb_peak,
        ambient_clipped=amb_clipped,
        snap_count=len(snap_candidates),
        negative_candidates_seen=len(neg_all),
        negative_false_accepts=len(neg_accepted),
        warnings=tuple(warnings),
        recommended_config=recommended,
    )
