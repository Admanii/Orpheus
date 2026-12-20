"""Unit tests for audio device resolution and stream parameter negotiation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from orpheus.audio.device import (
    AudioDeviceError,
    AudioDeviceInfo,
    negotiate_stream_params,
    resolve_input_device,
)


def _sample_devices() -> list[AudioDeviceInfo]:
    return [
        AudioDeviceInfo(0, "Built-in Mic Array", 2, 48000, "Windows WASAPI", True),
        AudioDeviceInfo(1, "USB Lapel Microphone", 1, 44100, "Windows WASAPI", False),
    ]


def test_resolve_default_index_and_substring() -> None:
    devices = _sample_devices()
    assert resolve_input_device(None, devices=devices).index == 0
    assert resolve_input_device(1, devices=devices).name == "USB Lapel Microphone"
    assert resolve_input_device("lapel", devices=devices).index == 1
    assert resolve_input_device("Built-in Mic Array", devices=devices).index == 0


def test_resolve_errors_clearly() -> None:
    with pytest.raises(AudioDeviceError, match="No microphone input devices"):
        resolve_input_device(None, devices=[])
    with pytest.raises(AudioDeviceError, match="index 9 not found"):
        resolve_input_device(9, devices=_sample_devices())
    with pytest.raises(AudioDeviceError, match="matching 'missing'"):
        resolve_input_device("missing", devices=_sample_devices())


def test_negotiate_uses_native_sample_rate_not_hardcoded_44k() -> None:
    dev = _sample_devices()[0]  # native 48000 Hz
    fake_sd = SimpleNamespace(check_input_settings=lambda **_kw: None)
    with patch("orpheus.audio.device._get_sd", return_value=fake_sd):
        params = negotiate_stream_params(dev, target_block_ms=8.0)
    assert params.sample_rate == 48000
    assert params.block_size in (256, 512)


def test_negotiate_falls_back_when_preferred_rate_rejected() -> None:
    dev = _sample_devices()[0]

    def fake_check(*, device: int, channels: int, dtype: str, samplerate: int) -> None:
        del device, channels, dtype
        if samplerate != 48000:
            raise ValueError("Unsupported rate")

    fake_sd = SimpleNamespace(check_input_settings=fake_check)
    with patch("orpheus.audio.device._get_sd", return_value=fake_sd):
        params = negotiate_stream_params(dev, preferred_sample_rate=44100)
    assert params.sample_rate == 48000
