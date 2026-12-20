"""Deterministic synthetic WAV fixture generator for DSP tests and offline eval."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfilt

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def make_noise_floor(
    duration_s: float,
    sample_rate: int,
    *,
    rms: float = 0.002,
    hum_amp: float = 0.001,
    seed: int = 0,
) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    white = rng.standard_normal(n)
    white = white / (np.sqrt(np.mean(white**2)) + 1e-12) * rms
    hum = hum_amp * np.sin(2.0 * np.pi * 60.0 * t)
    return (white + hum).astype(np.float32)


def make_snap_event(
    sample_rate: int,
    *,
    peak_amp: float = 0.55,
    decay_tau_s: float = 0.007,
    attack_ms: float = 0.8,
    reverb: bool = False,
    seed: int = 42,
) -> npt.NDArray[np.float32]:
    """Synthesize a crisp finger-snap impulse centered in 2.2-6.2 kHz."""
    rng = np.random.default_rng(seed)
    dur_s = 0.14
    n = round(dur_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate

    raw = rng.standard_normal(n)
    # Initial sharp transient attack + fast exponential decay.
    attack_s = attack_ms / 1000.0
    env = np.where(t < attack_s, t / max(attack_s, 1e-6), np.exp(-(t - attack_s) / decay_tau_s))

    # Shape spectrum into finger-snap band (2.0-6.5 kHz) plus a tiny click core.
    high_cut = min(6500.0, 0.42 * sample_rate)
    sos = butter(3, [2000.0, high_cut], btype="bandpass", fs=sample_rate, output="sos")
    burst = sosfilt(sos, raw)
    # Mix a small broadband transient to mimic fingertip crack.
    sig = (0.85 * burst + 0.15 * raw) * env

    # Normalize peak amplitude.
    peak = float(np.max(np.abs(sig))) + 1e-12
    sig = (sig / peak) * peak_amp

    if reverb:
        out = sig.copy()
        for delay_ms, gain in ((11.0, 0.32), (21.0, 0.18), (33.0, 0.09)):
            shift = round(sample_rate * delay_ms / 1000.0)
            if shift < n:
                out[shift:] += gain * sig[:-shift]
        out_peak = float(np.max(np.abs(out))) + 1e-12
        sig = (out / out_peak) * peak_amp

    return sig.astype(np.float32)


def make_desk_thud(
    sample_rate: int, *, peak_amp: float = 0.65, seed: int = 7
) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    n = round(0.18 * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    tone = np.sin(2.0 * np.pi * 145.0 * t) + 0.35 * np.sin(2.0 * np.pi * 240.0 * t)
    noise = rng.standard_normal(n) * 0.05
    sos = butter(3, 500.0, btype="lowpass", fs=sample_rate, output="sos")
    body = sosfilt(sos, tone + noise) * np.exp(-t / 0.032)
    body = (body / (np.max(np.abs(body)) + 1e-12)) * peak_amp
    return body.astype(np.float32)


def make_speech_burst(
    sample_rate: int,
    *,
    duration_s: float = 0.28,
    peak_amp: float = 0.35,
    seed: int = 11,
) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    f0 = 135.0
    voiced = sum((1.0 / k) * np.sin(2.0 * np.pi * k * f0 * t) for k in range(1, 10))
    fricative = rng.standard_normal(n) * 0.18
    # Smooth syllable envelope (slow attack & decay).
    env = np.sin(np.pi * t / duration_s) ** 0.8
    sig = (voiced * 0.65 + fricative) * env
    sig = (sig / (np.max(np.abs(sig)) + 1e-12)) * peak_amp
    return sig.astype(np.float32)


def make_applause_train(
    sample_rate: int, *, duration_s: float = 1.6, seed: int = 19
) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    n = round(duration_s * sample_rate)
    out = np.zeros(n, dtype=np.float64)
    # Overlapping dense claps prevent clean transient decay.
    for offset_ms in range(0, int(duration_s * 1000) - 100, 38):
        start = round((offset_ms + rng.uniform(-8.0, 8.0)) * sample_rate / 1000.0)
        start = max(0, min(n - 1, start))
        clap_len = min(round(0.095 * sample_rate), n - start)
        t = np.arange(clap_len, dtype=np.float64) / sample_rate
        raw = rng.standard_normal(clap_len)
        sos = butter(
            2,
            [900.0, min(5500.0, 0.42 * sample_rate)],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        clap = sosfilt(sos, raw) * np.exp(-t / 0.030)
        out[start : start + clap_len] += clap * rng.uniform(0.6, 1.0)
    peak = float(np.max(np.abs(out))) + 1e-12
    return ((out / peak) * 0.48).astype(np.float32)


def make_clipped_bump(sample_rate: int, *, seed: int = 23) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    n = round(0.10 * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    raw = (rng.standard_normal(n) * 3.0 + 1.5 * np.sin(2.0 * np.pi * 120.0 * t)) * np.exp(
        -t / 0.015
    )
    return np.clip(raw, -1.0, 1.0).astype(np.float32)


def _overlay(
    base: npt.NDArray[np.float32],
    event: npt.NDArray[np.float32],
    start_s: float,
    sample_rate: int,
) -> None:
    idx = round(start_s * sample_rate)
    if idx >= base.shape[0]:
        return
    end = min(base.shape[0], idx + event.shape[0])
    base[idx:end] = np.clip(base[idx:end] + event[: end - idx], -1.0, 1.0)


def write_wav_pcm16(path: Path, samples: npt.NDArray[np.float32], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def generate_all(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, int]:
    """Generate synthetic fixture WAVs + manifest.json mapping file -> expected snap count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, int] = {}

    for tag, sr in (("44k", 44100), ("48k", 48000)):
        clean = make_noise_floor(3.0, sr, seed=1)
        for idx, t_s in enumerate((0.8, 1.9)):
            _overlay(clean, make_snap_event(sr, peak_amp=0.55, seed=10 + idx), t_s, sr)
        name = f"positive_snap_clean_{tag}.wav"
        write_wav_pcm16(output_dir / name, clean, sr)
        manifest[name] = 2

    sr = 48000
    quiet = make_noise_floor(2.6, sr, rms=0.0015, seed=2)
    _overlay(quiet, make_snap_event(sr, peak_amp=0.14, seed=20), 1.0, sr)
    write_wav_pcm16(output_dir / "positive_snap_quiet_48k.wav", quiet, sr)
    manifest["positive_snap_quiet_48k.wav"] = 1

    reverb = make_noise_floor(2.6, sr, rms=0.002, seed=3)
    _overlay(
        reverb, make_snap_event(sr, peak_amp=0.50, decay_tau_s=0.009, reverb=True, seed=30), 1.0, sr
    )
    write_wav_pcm16(output_dir / "positive_snap_reverb_48k.wav", reverb, sr)
    manifest["positive_snap_reverb_48k.wav"] = 1

    write_wav_pcm16(output_dir / "negative_silence_48k.wav", np.zeros(2 * sr, dtype=np.float32), sr)
    manifest["negative_silence_48k.wav"] = 0

    write_wav_pcm16(
        output_dir / "negative_noise_floor_48k.wav",
        make_noise_floor(3.0, sr, rms=0.015, hum_amp=0.01, seed=4),
        sr,
    )
    manifest["negative_noise_floor_48k.wav"] = 0

    thud = make_noise_floor(2.8, sr, seed=5)
    _overlay(thud, make_desk_thud(sr, seed=50), 0.9, sr)
    _overlay(thud, make_desk_thud(sr, seed=51), 1.8, sr)
    write_wav_pcm16(output_dir / "negative_desk_thud_48k.wav", thud, sr)
    manifest["negative_desk_thud_48k.wav"] = 0

    speech = make_noise_floor(3.0, sr, seed=6)
    _overlay(speech, make_speech_burst(sr, seed=60), 0.7, sr)
    _overlay(speech, make_speech_burst(sr, duration_s=0.35, seed=61), 1.6, sr)
    write_wav_pcm16(output_dir / "negative_speech_bursts_48k.wav", speech, sr)
    manifest["negative_speech_bursts_48k.wav"] = 0

    applause = make_noise_floor(3.0, sr, seed=7)
    _overlay(applause, make_applause_train(sr, duration_s=1.5, seed=70), 0.7, sr)
    write_wav_pcm16(output_dir / "negative_applause_48k.wav", applause, sr)
    manifest["negative_applause_48k.wav"] = 0

    bump = make_noise_floor(2.4, sr, seed=8)
    _overlay(bump, make_clipped_bump(sr, seed=80), 1.0, sr)
    write_wav_pcm16(output_dir / "negative_clipped_bump_48k.wav", bump, sr)
    manifest["negative_clipped_bump_48k.wav"] = 0

    mixed = make_noise_floor(6.5, sr, rms=0.002, seed=9)
    _overlay(mixed, make_speech_burst(sr, seed=90), 0.6, sr)
    _overlay(mixed, make_snap_event(sr, peak_amp=0.52, seed=91), 1.4, sr)
    _overlay(mixed, make_desk_thud(sr, seed=92), 2.5, sr)
    _overlay(mixed, make_snap_event(sr, peak_amp=0.45, seed=93), 3.4, sr)
    _overlay(mixed, make_speech_burst(sr, seed=94), 4.2, sr)
    _overlay(mixed, make_snap_event(sr, peak_amp=0.50, reverb=True, seed=95), 5.2, sr)
    write_wav_pcm16(output_dir / "mixed_presentation_48k.wav", mixed, sr)
    manifest["mixed_presentation_48k.wav"] = 3

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = generate_all()
    print(f"Generated {len(result)} synthetic WAV fixtures in {DEFAULT_OUTPUT_DIR}")
