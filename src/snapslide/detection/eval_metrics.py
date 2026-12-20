"""Offline WAV loading and evaluation metrics for tuning the DSP detector."""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from snapslide.core.config import DetectorConfig
from snapslide.detection.dsp import DSPSnapDetector


@dataclass(frozen=True, slots=True)
class FileEvalResult:
    """Evaluation summary for a single WAV file."""

    filename: str
    expected_snaps: int
    detected_snaps: int
    duration_s: float
    sample_rate: int
    mean_latency_ms: float
    rejected_gates: dict[str, int]


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregated offline evaluation metrics across a fixture dataset."""

    files: list[FileEvalResult]
    true_positives: int
    false_positives: int
    false_negatives: int
    total_negative_duration_s: float
    precision: float
    recall: float
    f1: float
    false_positives_per_hour: float
    p50_latency_ms: float
    p95_latency_ms: float


def load_wav_mono_float32(path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Load a PCM WAV file (8/16/32-bit) into mono float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr.astype(np.float32), sample_rate


def evaluate_wav(
    path: Path,
    *,
    expected_snaps: int,
    detector_config: DetectorConfig | None = None,
    chunk_frames: int = 256,
    cooldown_ms: float = 600.0,
) -> tuple[FileEvalResult, list[float]]:
    """Run the streaming DSP detector over a WAV file with cooldown emulation."""
    audio, sr = load_wav_mono_float32(path)
    detector = DSPSnapDetector(detector_config)
    detected_count = 0
    last_trigger_ns: int | None = None
    cooldown_ns = round(cooldown_ms * 1_000_000)
    latencies: list[float] = []
    rejected_gates: dict[str, int] = {}

    for start in range(0, audio.shape[0], chunk_frames):
        chunk = audio[start : start + chunk_frames]
        ts_ns = round(((start + chunk.shape[0]) / sr) * 1_000_000_000)
        results = detector.process_chunk(chunk, sr, ts_ns, include_rejected=True)
        for res in results:
            if not res.accepted:
                gate = res.failed_gate or "unknown"
                rejected_gates[gate] = rejected_gates.get(gate, 0) + 1
                continue
            if last_trigger_ns is None or (res.timestamp_ns - last_trigger_ns) >= cooldown_ns:
                detected_count += 1
                last_trigger_ns = res.timestamp_ns
                latencies.append(res.latency_ms)

    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    duration_s = audio.shape[0] / sr
    return (
        FileEvalResult(
            filename=path.name,
            expected_snaps=expected_snaps,
            detected_snaps=detected_count,
            duration_s=duration_s,
            sample_rate=sr,
            mean_latency_ms=mean_lat,
            rejected_gates=rejected_gates,
        ),
        latencies,
    )


def evaluate_manifest(
    fixtures_dir: Path,
    *,
    detector_config: DetectorConfig | None = None,
    cooldown_ms: float = 600.0,
) -> EvalReport:
    """Evaluate all WAV files listed in `fixtures_dir/manifest.json`."""
    manifest_path = fixtures_dir / "manifest.json"
    manifest: dict[str, int] = json.loads(manifest_path.read_text(encoding="utf-8"))

    file_results: list[FileEvalResult] = []
    all_latencies: list[float] = []
    tp = 0
    fp = 0
    fn = 0
    neg_dur_s = 0.0

    for filename, expected in manifest.items():
        wav_path = fixtures_dir / filename
        res, lats = evaluate_wav(
            wav_path,
            expected_snaps=int(expected),
            detector_config=detector_config,
            cooldown_ms=cooldown_ms,
        )
        file_results.append(res)
        all_latencies.extend(lats)

        if res.expected_snaps == 0:
            neg_dur_s += res.duration_s
        matched = min(res.expected_snaps, res.detected_snaps)
        tp += matched
        fp += max(0, res.detected_snaps - res.expected_snaps)
        fn += max(0, res.expected_snaps - res.detected_snaps)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fp_per_hour = (fp / neg_dur_s * 3600.0) if neg_dur_s > 0 else 0.0
    p50 = float(np.percentile(all_latencies, 50)) if all_latencies else 0.0
    p95 = float(np.percentile(all_latencies, 95)) if all_latencies else 0.0

    return EvalReport(
        files=file_results,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        total_negative_duration_s=neg_dur_s,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positives_per_hour=fp_per_hour,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
    )
