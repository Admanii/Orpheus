"""Unit tests for configuration schema, atomic persistence, and corruption recovery."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from snapslide.core.config import (
    AppConfig,
    ControlConfig,
    DetectorConfig,
    InputMode,
    SensitivityPreset,
    VoiceConfig,
    apply_sensitivity_preset,
    load_config,
    save_config,
)


def test_default_config_is_valid() -> None:
    cfg = AppConfig()
    assert cfg.schema_version == 1
    assert cfg.control.input_mode == InputMode.HYBRID
    assert cfg.detector.bandpass_low_hz < cfg.detector.bandpass_high_hz
    assert cfg.control.double_snap_min_gap_ms < cfg.control.double_snap_window_ms


def test_detector_band_validation() -> None:
    with pytest.raises(ValidationError):
        DetectorConfig(bandpass_low_hz=6000.0, bandpass_high_hz=5000.0)
    with pytest.raises(ValidationError):
        DetectorConfig(low_ref_high_hz=2000.0, bandpass_low_hz=1800.0)


def test_double_snap_window_validation() -> None:
    with pytest.raises(ValidationError):
        ControlConfig(double_snap_min_gap_ms=400.0, double_snap_window_ms=300.0)


def test_schema_version_validation() -> None:
    with pytest.raises(ValidationError):
        AppConfig(schema_version=99)


def test_load_missing_returns_defaults(tmp_path: Path) -> None:
    cfg, warning = load_config(tmp_path / "missing.toml")
    assert warning is None
    assert cfg == AppConfig()


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    original = AppConfig(
        detector=DetectorConfig(min_snr_db=22.5, max_decay_ms=65.0),
        control=ControlConfig(cooldown_ms=750.0, foreground_allowlist=["PowerPoint"]),
    )
    saved = save_config(original, path)
    assert saved == path
    loaded, warning = load_config(path)
    assert warning is None
    assert loaded == original


def test_save_creates_backup_when_requested(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(AppConfig(), path)
    save_config(AppConfig(control=ControlConfig(cooldown_ms=900.0)), path, backup_existing=True)
    backups = list(tmp_path.glob("config.toml.bak.*"))
    assert len(backups) == 1


def test_corrupt_toml_recovers_and_backs_up(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("this is not valid [ toml", encoding="utf-8")

    cfg, warning = load_config(path)
    assert cfg == AppConfig()
    assert warning is not None
    assert not path.exists()
    backups = list(tmp_path.glob("config.toml.bak.*"))
    assert len(backups) == 1


def test_invalid_schema_values_recover_and_back_up(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("schema_version = 42\n", encoding="utf-8")

    cfg, warning = load_config(path)
    assert cfg == AppConfig()
    assert warning is not None
    assert len(list(tmp_path.glob("config.toml.bak.*"))) == 1


def test_apply_sensitivity_presets() -> None:
    base = DetectorConfig()
    low = apply_sensitivity_preset(base, SensitivityPreset.LOW)
    med = apply_sensitivity_preset(base, SensitivityPreset.MEDIUM)
    high = apply_sensitivity_preset(base, SensitivityPreset.HIGH)
    assert high.min_snr_db < med.min_snr_db < low.min_snr_db
    assert high.min_peak_abs < med.min_peak_abs < low.min_peak_abs


def test_voice_config_validation_and_roundtrip(tmp_path: Path) -> None:
    defaults = VoiceConfig()
    assert defaults.next_phrases == ["next"]
    assert defaults.previous_phrases == ["back"]

    with pytest.raises(ValidationError):
        VoiceConfig(next_phrases=["  "])
    with pytest.raises(ValidationError):
        VoiceConfig(next_phrases=["Next"], previous_phrases=["next"])

    path = tmp_path / "voice_config.toml"
    original = AppConfig(
        control=ControlConfig(input_mode=InputMode.HYBRID),
        voice=VoiceConfig(
            next_phrases=["Next Slide", "Go Forward"],
            previous_phrases=["Previous Slide"],
            require_exact_phrase=False,
            cooldown_ms=1500.0,
        ),
    )
    save_config(original, path)
    loaded, warning = load_config(path)
    assert warning is None
    assert loaded.control.input_mode == InputMode.HYBRID
    assert loaded.voice.next_phrases == ["next slide", "go forward"]
    assert loaded.voice.require_exact_phrase is False
    assert loaded.voice.cooldown_ms == 1500.0
