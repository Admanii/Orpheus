"""Audio input device discovery and native sample-rate negotiation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def _get_sd() -> Any:
    """Import `sounddevice` lazily so headless environments can import Orpheus safely."""
    import sounddevice as sd

    return sd


class AudioDeviceError(RuntimeError):
    """Raised when no usable microphone device can be resolved or opened."""


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Metadata describing an available input audio device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: int
    hostapi_name: str
    is_default_input: bool


@dataclass(frozen=True, slots=True)
class StreamParams:
    """Negotiated real-time input stream parameters."""

    device: AudioDeviceInfo
    sample_rate: int
    block_size: int
    channels: int = 1


def _nearest_power_of_two(value: float, minimum: int = 64, maximum: int = 2048) -> int:
    clamped = max(minimum, min(maximum, round(value)))
    lower = 1 << (clamped.bit_length() - 1)
    upper = lower << 1
    candidate = lower if (clamped - lower) <= (upper - clamped) else upper
    return max(minimum, min(maximum, candidate))


def list_input_devices() -> list[AudioDeviceInfo]:
    """Return all available audio input devices reported by PortAudio."""
    try:
        sd = _get_sd()
        raw_devices: Any = sd.query_devices()
        raw_hostapis: Any = sd.query_hostapis()
        default_in = (
            sd.default.device[0]
            if isinstance(sd.default.device, (list, tuple))
            else sd.default.device
        )
    except Exception as exc:
        raise AudioDeviceError(
            "Unable to query audio devices. Verify microphone drivers and Windows "
            "Settings → Privacy & security → Microphone permissions."
        ) from exc

    hostapi_names = [str(api.get("name", "Unknown")) for api in raw_hostapis]
    devices: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(raw_devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        hostapi_idx = int(dev.get("hostapi", 0))
        hostapi_name = (
            hostapi_names[hostapi_idx] if 0 <= hostapi_idx < len(hostapi_names) else "Unknown"
        )
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=max_in,
                default_samplerate=max(8000, round(float(dev.get("default_samplerate", 48000.0)))),
                hostapi_name=hostapi_name,
                is_default_input=(idx == default_in),
            )
        )
    return devices


def resolve_input_device(
    selector: str | int | None = None,
    *,
    devices: list[AudioDeviceInfo] | None = None,
) -> AudioDeviceInfo:
    """Resolve user device selector (None=default, index, or name substring)."""
    available = list_input_devices() if devices is None else devices
    if not available:
        raise AudioDeviceError(
            "No microphone input devices found. Connect a microphone and check "
            "Windows Settings → Privacy & security → Microphone."
        )

    if selector is None:
        for dev in available:
            if dev.is_default_input:
                return dev
        return available[0]

    if isinstance(selector, int) or (isinstance(selector, str) and selector.isdigit()):
        target_idx = int(selector)
        for dev in available:
            if dev.index == target_idx:
                return dev
        raise AudioDeviceError(f"Audio input device index {target_idx} not found.")

    needle = selector.strip().lower()
    exact = [dev for dev in available if dev.name.lower() == needle]
    if exact:
        return exact[0]
    partial = [dev for dev in available if needle in dev.name.lower()]
    if partial:
        return partial[0]

    names = ", ".join(f"[{d.index}] {d.name}" for d in available[:6])
    raise AudioDeviceError(f"No microphone matching '{selector}'. Available: {names}")


def negotiate_stream_params(
    device: AudioDeviceInfo,
    *,
    target_block_ms: float = 8.0,
    preferred_sample_rate: int | None = None,
) -> StreamParams:
    """Pick a supported sample rate (never hardcoded) and power-of-2 block size."""
    candidates: list[int] = []
    if preferred_sample_rate is not None:
        candidates.append(int(preferred_sample_rate))
    if device.default_samplerate not in candidates:
        candidates.append(device.default_samplerate)
    for fallback in (48000, 44100, 32000, 16000):
        if fallback not in candidates:
            candidates.append(fallback)

    chosen_rate = device.default_samplerate
    try:
        sd = _get_sd()
    except Exception:
        logger.warning(
            "Could not initialize PortAudio to validate sample rate for '%s'; using native %d Hz.",
            device.name,
            device.default_samplerate,
        )
        raw_block = chosen_rate * (target_block_ms / 1000.0)
        block_size = _nearest_power_of_two(raw_block, minimum=64, maximum=2048)
        return StreamParams(
            device=device, sample_rate=chosen_rate, block_size=block_size, channels=1
        )

    for rate in candidates:
        try:
            sd.check_input_settings(
                device=device.index, channels=1, dtype="float32", samplerate=rate
            )
            chosen_rate = rate
            break
        except Exception:
            continue
    else:
        logger.warning(
            "Could not validate sample rate candidates for '%s'; trying native %d Hz.",
            device.name,
            device.default_samplerate,
        )

    raw_block = chosen_rate * (target_block_ms / 1000.0)
    block_size = _nearest_power_of_two(raw_block, minimum=64, maximum=2048)
    return StreamParams(device=device, sample_rate=chosen_rate, block_size=block_size, channels=1)
