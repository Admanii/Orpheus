"""Stateful multi-feature Butterworth DSP finger-snap detector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfilt

from snapslide.core.config import DetectorConfig
from snapslide.core.events import DetectionMetrics
from snapslide.detection.base import DetectionResult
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


@dataclass
class _CandidateState:
    start_timestamp_ns: int
    peak_timestamp_ns: int
    peak_short_rms: float
    peak_raw_abs: float
    baseline_rms: float
    initial_snr_db: float
    initial_onset: float
    peak_elapsed_hops: int = 0
    hops_since_peak: int = 0
    clipped_any: bool = False
    peak_frozen: bool = False
    raw_history: list[npt.NDArray[np.float32]] | None = None
    hf_history: list[npt.NDArray[np.float32]] | None = None
    lf_history: list[npt.NDArray[np.float32]] | None = None


class DSPSnapDetector:
    """Real-time chunk-size-independent DSP snap detector.

    Maintains continuous SOS filter states across chunks so chunk boundaries
    introduce zero artifacts. Dynamically adapts filter cutoffs to the stream's
    native sample rate (never assumes 44,100 Hz).
    """

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self._config = config or DetectorConfig()
        self._sample_rate: int | None = None
        self._hop_frames = 0
        self._short_frames = 0
        self._baseline_frames = 0
        self._history_frames = 0
        self._max_decay_hops = 0
        self._peak_track_hops = 0
        self._rearm_quiet_hops = 0

        self._sos_hf: npt.NDArray[np.float64] | None = None
        self._zi_hf: npt.NDArray[np.float64] | None = None
        self._sos_lf: npt.NDArray[np.float64] | None = None
        self._zi_lf: npt.NDArray[np.float64] | None = None

        self._pending_raw = np.empty(0, dtype=np.float32)
        self._hist_raw = np.empty(0, dtype=np.float32)
        self._hist_hf = np.empty(0, dtype=np.float32)
        self._hist_lf = np.empty(0, dtype=np.float32)

        self._noise_rms: float | None = None
        self._candidate: _CandidateState | None = None
        self._rearm_hops_left = 0
        self._alpha_up = 0.0
        self._alpha_down = 0.0

    @property
    def config(self) -> DetectorConfig:
        return self._config

    @property
    def noise_floor_rms(self) -> float:
        return 0.0 if self._noise_rms is None else self._noise_rms

    def update_config(self, config: DetectorConfig) -> None:
        """Apply updated detector thresholds without losing sample-rate setup."""
        prev_bands = (
            self._config.bandpass_low_hz,
            self._config.bandpass_high_hz,
            self._config.low_ref_low_hz,
            self._config.low_ref_high_hz,
            self._config.hop_ms,
            self._config.short_window_ms,
            self._config.baseline_window_ms,
            self._config.max_decay_ms,
        )
        new_bands = (
            config.bandpass_low_hz,
            config.bandpass_high_hz,
            config.low_ref_low_hz,
            config.low_ref_high_hz,
            config.hop_ms,
            config.short_window_ms,
            config.baseline_window_ms,
            config.max_decay_ms,
        )
        self._config = config
        if self._sample_rate is not None and prev_bands != new_bands:
            self._init_for_sample_rate(self._sample_rate)

    def reset(self) -> None:
        """Reset all filter states, rolling buffers, and adaptive noise estimates."""
        if self._sample_rate is not None:
            self._init_for_sample_rate(self._sample_rate)
        else:
            self._pending_raw = np.empty(0, dtype=np.float32)
            self._noise_rms = None
            self._candidate = None
            self._rearm_hops_left = 0

    def _init_for_sample_rate(self, sample_rate: int) -> None:
        if sample_rate < 8000:
            raise ValueError(f"Unsupported sample rate: {sample_rate} Hz")
        nyquist_cap = 0.45 * sample_rate
        cfg = self._config

        hf_low = min(cfg.bandpass_low_hz, nyquist_cap * 0.6)
        hf_high = min(cfg.bandpass_high_hz, nyquist_cap)
        if hf_low >= hf_high:
            hf_low = hf_high * 0.4

        lf_low = min(cfg.low_ref_low_hz, hf_low * 0.25)
        lf_high = min(cfg.low_ref_high_hz, hf_low * 0.85)
        if lf_low >= lf_high:
            lf_low = max(20.0, lf_high * 0.2)

        self._sos_hf = butter(3, [hf_low, hf_high], btype="bandpass", fs=sample_rate, output="sos")
        self._zi_hf = np.zeros((self._sos_hf.shape[0], 2), dtype=np.float64)
        self._sos_lf = butter(2, [lf_low, lf_high], btype="bandpass", fs=sample_rate, output="sos")
        self._zi_lf = np.zeros((self._sos_lf.shape[0], 2), dtype=np.float64)

        self._hop_frames = max(16, round(sample_rate * cfg.hop_ms / 1000.0))
        self._short_frames = max(
            self._hop_frames, round(sample_rate * cfg.short_window_ms / 1000.0)
        )
        self._baseline_frames = max(
            self._hop_frames * 2, round(sample_rate * cfg.baseline_window_ms / 1000.0)
        )
        self._history_frames = self._short_frames + self._baseline_frames + self._hop_frames * 2

        self._max_decay_hops = max(2, math.ceil(cfg.max_decay_ms / cfg.hop_ms))
        self._peak_track_hops = max(1, round(15.0 / cfg.hop_ms))
        self._rearm_quiet_hops = max(2, round(25.0 / cfg.hop_ms))

        dt_s = self._hop_frames / sample_rate
        self._alpha_up = 1.0 - math.exp(-dt_s / cfg.noise_floor_tau_up_s)
        self._alpha_down = 1.0 - math.exp(-dt_s / cfg.noise_floor_tau_down_s)

        self._pending_raw = np.empty(0, dtype=np.float32)
        self._hist_raw = np.zeros(self._history_frames, dtype=np.float32)
        self._hist_hf = np.zeros(self._history_frames, dtype=np.float32)
        self._hist_lf = np.zeros(self._history_frames, dtype=np.float32)
        self._noise_rms = None
        self._candidate = None
        self._rearm_hops_left = 0
        self._sample_rate = sample_rate

    def _push_history(
        self,
        raw_hop: npt.NDArray[np.float32],
        hf_hop: npt.NDArray[np.float32],
        lf_hop: npt.NDArray[np.float32],
    ) -> None:
        h = self._hop_frames
        self._hist_raw[:-h] = self._hist_raw[h:]
        self._hist_raw[-h:] = raw_hop
        self._hist_hf[:-h] = self._hist_hf[h:]
        self._hist_hf[-h:] = hf_hop
        self._hist_lf[:-h] = self._hist_lf[h:]
        self._hist_lf[-h:] = lf_hop

    def _update_noise_floor(self, hop_hf_rms: float) -> None:
        floor_min = 1e-5
        sample = max(floor_min, hop_hf_rms)
        if self._noise_rms is None:
            self._noise_rms = sample
            return
        if sample > self._noise_rms:
            self._noise_rms += self._alpha_up * (sample - self._noise_rms)
        else:
            self._noise_rms += self._alpha_down * (sample - self._noise_rms)

    def _finalize_candidate(
        self,
        cand: _CandidateState,
        timestamp_ns: int,
        decay_ms: float | None,
        decay_failed: bool,
    ) -> DetectionResult:
        cfg = self._config
        raw_seg = (
            np.concatenate(cand.raw_history) if cand.raw_history else np.empty(0, dtype=np.float32)
        )
        hf_seg = (
            np.concatenate(cand.hf_history) if cand.hf_history else np.empty(0, dtype=np.float32)
        )
        lf_seg = (
            np.concatenate(cand.lf_history) if cand.lf_history else np.empty(0, dtype=np.float32)
        )

        # Evaluate crest factor over the core transient around the peak (~30 ms).
        core_len = max(self._short_frames, round((self._sample_rate or 48000) * 0.030))
        crest_hf = crest_factor(hf_seg[:core_len])
        hf_lf = hf_lf_energy_ratio(hf_seg[:core_len], lf_seg[:core_len])
        raw_peak = max(cand.peak_raw_abs, peak_abs(raw_seg))
        clipped = cand.clipped_any or is_clipped(raw_seg)

        metrics = DetectionMetrics(
            snr_db=cand.initial_snr_db,
            onset_ratio=cand.initial_onset,
            crest_factor=crest_hf,
            hf_lf_ratio=hf_lf,
            decay_ms=decay_ms,
            peak_abs=raw_peak,
            clipped=clipped,
        )

        failed_gate = ""
        if cfg.reject_clipped and clipped:
            failed_gate = "clipped"
        elif decay_failed or decay_ms is None or decay_ms > cfg.max_decay_ms:
            failed_gate = "decay_too_long"
        elif cand.initial_snr_db < cfg.min_snr_db:
            failed_gate = "snr_too_low"
        elif cand.initial_onset < cfg.min_onset_ratio:
            failed_gate = "onset_too_slow"
        elif crest_hf < cfg.min_crest_factor:
            failed_gate = "crest_too_low"
        elif hf_lf < cfg.min_hf_lf_ratio:
            failed_gate = "hf_lf_too_low"

        accepted = failed_gate == ""
        confidence = (
            compute_confidence(
                measured_snr_db=cand.initial_snr_db,
                min_snr_db=cfg.min_snr_db,
                measured_crest=crest_hf,
                min_crest=cfg.min_crest_factor,
                measured_hf_lf=hf_lf,
                min_hf_lf=cfg.min_hf_lf_ratio,
                decay_ms=decay_ms if decay_ms is not None else cfg.max_decay_ms,
                max_decay_ms=cfg.max_decay_ms,
            )
            if accepted
            else 0.0
        )
        latency_ms = max(0.0, (timestamp_ns - cand.peak_timestamp_ns) / 1_000_000.0)
        return DetectionResult(
            timestamp_ns=timestamp_ns,
            accepted=accepted,
            confidence=confidence,
            metrics=metrics,
            failed_gate=failed_gate,
            latency_ms=latency_ms,
        )

    def process_chunk(
        self,
        chunk: npt.NDArray[np.float32],
        sample_rate: int,
        timestamp_ns: int,
        *,
        include_rejected: bool = False,
    ) -> list[DetectionResult]:
        """Process a chunk of mono float32 audio and return detection results."""
        if chunk.size == 0:
            return []
        if self._sample_rate != sample_rate or self._sos_hf is None or self._sos_lf is None:
            self._init_for_sample_rate(sample_rate)

        assert self._sos_hf is not None and self._zi_hf is not None
        assert self._sos_lf is not None and self._zi_lf is not None

        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
        data = np.concatenate([self._pending_raw, mono]) if self._pending_raw.size > 0 else mono

        results: list[DetectionResult] = []
        h = self._hop_frames
        n_hops = data.shape[0] // h
        consumed = n_hops * h
        hop_ns = round((h / sample_rate) * 1_000_000_000)

        for hop_idx in range(n_hops):
            start = hop_idx * h
            raw_hop = data[start : start + h]
            # Remove simple DC offset implicitly via bandpass filters.
            hf_hop_64, self._zi_hf = sosfilt(self._sos_hf, raw_hop, zi=self._zi_hf)
            lf_hop_64, self._zi_lf = sosfilt(self._sos_lf, raw_hop, zi=self._zi_lf)
            hf_hop = hf_hop_64.astype(np.float32)
            lf_hop = lf_hop_64.astype(np.float32)

            self._push_history(raw_hop, hf_hop, lf_hop)
            # Approximate per-hop timestamp ending at `timestamp_ns`.
            hops_from_end = n_hops - 1 - hop_idx
            hop_ts = timestamp_ns - hops_from_end * hop_ns

            short_hf = self._hist_hf[-self._short_frames :]
            base_hf = self._hist_hf[
                -(self._short_frames + self._baseline_frames) : -self._short_frames
            ]
            short_rms = rms_energy(short_hf)
            base_rms = rms_energy(base_hf)
            hop_raw_peak = peak_abs(raw_hop)
            hop_clipped = is_clipped(raw_hop)

            if self._candidate is None:
                if self._rearm_hops_left > 0:
                    self._rearm_hops_left -= 1
                    continue

                # Freeze noise floor adaptation when a strong transient is occurring.
                noise_ref = self._noise_rms if self._noise_rms is not None else max(1e-5, short_rms)
                cur_snr = snr_db(short_rms, noise_ref)
                cur_onset = onset_ratio(short_rms, base_rms)
                cfg = self._config

                if (
                    self._noise_rms is not None
                    and hop_raw_peak >= cfg.min_peak_abs
                    and cur_snr >= cfg.min_snr_db
                    and cur_onset >= cfg.min_onset_ratio
                ):
                    self._candidate = _CandidateState(
                        start_timestamp_ns=hop_ts,
                        peak_timestamp_ns=hop_ts,
                        peak_short_rms=short_rms,
                        peak_raw_abs=hop_raw_peak,
                        baseline_rms=base_rms,
                        initial_snr_db=cur_snr,
                        initial_onset=cur_onset,
                        clipped_any=hop_clipped,
                        raw_history=[raw_hop.copy()],
                        hf_history=[hf_hop.copy()],
                        lf_history=[lf_hop.copy()],
                    )
                else:
                    self._update_noise_floor(short_rms)
            else:
                cand = self._candidate
                assert cand.raw_history is not None
                assert cand.hf_history is not None
                assert cand.lf_history is not None
                cand.raw_history.append(raw_hop.copy())
                cand.hf_history.append(hf_hop.copy())
                cand.lf_history.append(lf_hop.copy())
                cand.peak_raw_abs = max(cand.peak_raw_abs, hop_raw_peak)
                cand.clipped_any = cand.clipped_any or hop_clipped
                cand.peak_elapsed_hops += 1

                if (
                    not cand.peak_frozen
                    and short_rms >= cand.peak_short_rms
                    and cand.peak_elapsed_hops <= self._peak_track_hops
                ):
                    cand.peak_short_rms = short_rms
                    cand.peak_timestamp_ns = hop_ts
                    cand.hops_since_peak = 0
                    noise_ref = (
                        self._noise_rms
                        if self._noise_rms is not None
                        else max(1e-5, cand.baseline_rms)
                    )
                    cand.initial_snr_db = max(cand.initial_snr_db, snr_db(short_rms, noise_ref))
                    cand.initial_onset = max(
                        cand.initial_onset, onset_ratio(short_rms, cand.baseline_rms)
                    )
                else:
                    cand.peak_frozen = True
                    cand.hops_since_peak += 1

                decay_threshold = cand.peak_short_rms * self._config.decay_drop_ratio
                if short_rms <= decay_threshold:
                    decay_ms = cand.hops_since_peak * self._config.hop_ms
                    result = self._finalize_candidate(
                        cand, hop_ts, decay_ms=decay_ms, decay_failed=False
                    )
                    self._candidate = None
                    self._rearm_hops_left = self._rearm_quiet_hops
                    if result.accepted or include_rejected:
                        results.append(result)
                elif cand.hops_since_peak >= self._max_decay_hops:
                    result = self._finalize_candidate(
                        cand, hop_ts, decay_ms=None, decay_failed=True
                    )
                    self._candidate = None
                    self._rearm_hops_left = self._rearm_quiet_hops
                    if result.accepted or include_rejected:
                        results.append(result)

        self._pending_raw = data[consumed:].copy()
        return results
