"""Typed TOML configuration schema, validation, and atomic persistence."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)

CURRENT_SCHEMA_VERSION = 1


class InputMode(StrEnum):
    """Active input modality for triggering slide actions."""

    SNAP = "snap"
    VOICE = "voice"
    HYBRID = "hybrid"


class GestureMode(StrEnum):
    """How snap counts map to slide navigation."""

    SINGLE_ONLY = "single_only"
    SINGLE_AND_DOUBLE = "single_and_double"


class OutputBackend(StrEnum):
    """Active slide controller backend."""

    KEYBOARD = "keyboard"
    POWERPOINT_COM = "powerpoint_com"
    DRY_RUN = "dry_run"


class SensitivityPreset(StrEnum):
    """Convenience presets scaling DSP detection thresholds."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AudioConfig(BaseModel):
    """Audio capture configuration."""

    model_config = ConfigDict(extra="ignore")

    device: str | int | None = None
    target_block_ms: float = Field(default=8.0, ge=2.0, le=30.0)
    ring_buffer_seconds: float = Field(default=4.0, ge=1.0, le=15.0)
    preferred_sample_rate: int | None = Field(default=None, ge=8000, le=192000)


class DetectorConfig(BaseModel):
    """Multi-feature DSP snap detector thresholds."""

    model_config = ConfigDict(extra="ignore")

    bandpass_low_hz: float = Field(default=1800.0, ge=500.0, le=12000.0)
    bandpass_high_hz: float = Field(default=7500.0, ge=1500.0, le=20000.0)
    low_ref_low_hz: float = Field(default=100.0, ge=20.0, le=1000.0)
    low_ref_high_hz: float = Field(default=800.0, ge=100.0, le=3000.0)
    hop_ms: float = Field(default=5.0, ge=1.0, le=20.0)
    short_window_ms: float = Field(default=6.0, ge=2.0, le=25.0)
    baseline_window_ms: float = Field(default=40.0, ge=15.0, le=200.0)
    min_snr_db: float = Field(default=19.0, ge=6.0, le=45.0)
    min_onset_ratio: float = Field(default=6.0, ge=1.5, le=100.0)
    min_crest_factor: float = Field(default=3.6, ge=1.5, le=20.0)
    min_hf_lf_ratio: float = Field(default=2.2, ge=0.3, le=50.0)
    max_decay_ms: float = Field(default=70.0, ge=15.0, le=250.0)
    decay_drop_ratio: float = Field(default=0.30, ge=0.05, le=0.80)
    min_peak_abs: float = Field(default=0.02, ge=0.001, le=0.80)
    reject_clipped: bool = True
    noise_floor_tau_up_s: float = Field(default=4.0, ge=0.5, le=30.0)
    noise_floor_tau_down_s: float = Field(default=0.4, ge=0.05, le=10.0)
    vision_gate_enabled: bool = False
    vision_gate_window_ms: float = Field(default=250.0, ge=50.0, le=1000.0)

    @model_validator(mode="after")
    def _validate_bands(self) -> DetectorConfig:
        if self.bandpass_low_hz >= self.bandpass_high_hz:
            raise ValueError("bandpass_low_hz must be less than bandpass_high_hz")
        if self.low_ref_low_hz >= self.low_ref_high_hz:
            raise ValueError("low_ref_low_hz must be less than low_ref_high_hz")
        if self.low_ref_high_hz >= self.bandpass_low_hz:
            raise ValueError("low_ref_high_hz must be less than bandpass_low_hz")
        return self


class VoiceConfig(BaseModel):
    """Offline voice-command spotting configuration (Vosk grammar backend)."""

    model_config = ConfigDict(extra="ignore")

    model_path: str | None = None
    next_phrases: list[str] = Field(default_factory=lambda: ["next"])
    previous_phrases: list[str] = Field(default_factory=lambda: ["back"])
    require_exact_phrase: bool = True
    cooldown_ms: float = Field(default=1200.0, ge=300.0, le=5000.0)
    trigger_on_partial: bool = False
    min_rms_gate: float = Field(default=0.005, ge=0.0, le=0.2)
    max_queue_chunks: int = Field(default=64, ge=8, le=512)

    @model_validator(mode="after")
    def _validate_phrases(self) -> VoiceConfig:
        norm_next = [p.strip().lower() for p in self.next_phrases if p.strip()]
        norm_prev = [p.strip().lower() for p in self.previous_phrases if p.strip()]
        if not norm_next:
            raise ValueError("next_phrases must contain at least one non-empty phrase")
        if not norm_prev:
            raise ValueError("previous_phrases must contain at least one non-empty phrase")
        overlap = set(norm_next) & set(norm_prev)
        if overlap:
            raise ValueError(
                f"next_phrases and previous_phrases must be disjoint (overlap: {sorted(overlap)})"
            )
        self.next_phrases = norm_next
        self.previous_phrases = norm_prev
        return self


class ControlConfig(BaseModel):
    """State machine, gesture timing, and slide output settings."""

    model_config = ConfigDict(extra="ignore")

    input_mode: InputMode = InputMode.HYBRID
    gesture_mode: GestureMode = GestureMode.SINGLE_ONLY
    output_backend: OutputBackend = OutputBackend.KEYBOARD
    start_armed: bool = True
    cooldown_ms: float = Field(default=600.0, ge=100.0, le=3000.0)
    double_snap_min_gap_ms: float = Field(default=110.0, ge=40.0, le=500.0)
    double_snap_window_ms: float = Field(default=380.0, ge=150.0, le=1200.0)
    foreground_allowlist: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_double_snap(self) -> ControlConfig:
        if self.double_snap_min_gap_ms >= self.double_snap_window_ms:
            raise ValueError("double_snap_min_gap_ms must be less than double_snap_window_ms")
        return self


class UIConfig(BaseModel):
    """Tray UI, hotkey, and overlay settings."""

    model_config = ConfigDict(extra="ignore")

    toggle_hotkey: str = "ctrl+alt+s"
    show_overlay_dot: bool = False
    overlay_position: str = Field(
        default="top-right", pattern="^(top-left|top-right|bottom-left|bottom-right)$"
    )
    sensitivity_preset: SensitivityPreset = SensitivityPreset.MEDIUM


class AppConfig(BaseModel):
    """Top-level SnapSlide configuration."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = CURRENT_SCHEMA_VERSION
    audio: AudioConfig = Field(default_factory=AudioConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    ui: UIConfig = Field(default_factory=UIConfig)

    @model_validator(mode="after")
    def _check_schema_version(self) -> AppConfig:
        if self.schema_version != CURRENT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {self.schema_version} (expected {CURRENT_SCHEMA_VERSION})"
            )
        return self


def apply_sensitivity_preset(detector: DetectorConfig, preset: SensitivityPreset) -> DetectorConfig:
    """Return a copy of `detector` tuned for the requested sensitivity preset."""
    if preset == SensitivityPreset.LOW:
        return detector.model_copy(
            update={
                "min_snr_db": 23.0,
                "min_onset_ratio": 8.0,
                "min_crest_factor": 4.4,
                "min_hf_lf_ratio": 3.0,
                "min_peak_abs": 0.035,
            }
        )
    if preset == SensitivityPreset.HIGH:
        return detector.model_copy(
            update={
                "min_snr_db": 15.0,
                "min_onset_ratio": 4.5,
                "min_crest_factor": 3.1,
                "min_hf_lf_ratio": 1.6,
                "min_peak_abs": 0.012,
            }
        )
    return detector.model_copy(
        update={
            "min_snr_db": 19.0,
            "min_onset_ratio": 6.0,
            "min_crest_factor": 3.6,
            "min_hf_lf_ratio": 2.2,
            "min_peak_abs": 0.02,
        }
    )


def get_app_data_dir() -> Path:
    """Return OS-appropriate configuration/log directory for SnapSlide."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "snapslide"


def get_default_config_path() -> Path:
    """Return default config file path (`%APPDATA%/snapslide/config.toml` on Windows)."""
    return get_app_data_dir() / "config.toml"


def get_default_log_dir() -> Path:
    """Return default rotating log directory."""
    return get_app_data_dir() / "logs"


def _strip_none(obj: Any) -> Any:
    """Recursively drop keys whose value is None because TOML has no null type."""
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(item) for item in obj]
    return obj


def _backup_corrupt_file(path: Path) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = path.with_name(f"{path.name}.bak.{timestamp}")
    suffix = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.bak.{timestamp}.{suffix}")
        suffix += 1
    os.replace(path, backup)
    return backup


def load_config(path: Path | None = None) -> tuple[AppConfig, str | None]:
    """Load config from TOML, recovering gracefully if corrupt.

    Returns `(config, warning_message)`. `warning_message` is `None` on clean load
    or when the file does not exist yet.
    """
    cfg_path = path or get_default_config_path()
    if not cfg_path.exists():
        return AppConfig(), None

    try:
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        config = AppConfig.model_validate(raw)
        return config, None
    except (
        OSError,
        UnicodeDecodeError,
        tomllib.TOMLDecodeError,
        ValidationError,
        ValueError,
    ) as exc:
        warning = f"Config file {cfg_path} was invalid ({exc}); using defaults."
        try:
            backup = _backup_corrupt_file(cfg_path)
            warning = f"{warning} Corrupt file backed up to {backup}."
        except OSError as backup_exc:
            logger.error("Failed to back up corrupt config %s: %s", cfg_path, backup_exc)
        logger.error(warning)
        return AppConfig(), warning


def save_config(
    config: AppConfig, path: Path | None = None, *, backup_existing: bool = False
) -> Path:
    """Persist configuration atomically using temp file + fsync + replace."""
    cfg_path = path or get_default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    if backup_existing and cfg_path.exists():
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup_path = cfg_path.with_name(f"{cfg_path.name}.bak.{timestamp}")
        try:
            backup_path.write_bytes(cfg_path.read_bytes())
        except OSError as exc:
            logger.warning("Could not create config backup %s: %s", backup_path, exc)

    payload = _strip_none(config.model_dump(mode="json"))
    encoded = tomli_w.dumps(payload).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(dir=cfg_path.parent, prefix=".config.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, cfg_path)
    except Exception:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
    return cfg_path
