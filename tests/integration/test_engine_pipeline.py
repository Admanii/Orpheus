"""Integration tests streaming synthetic audio through SnapSlideEngine."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from snapslide.control.state_machine import EngineState
from snapslide.core.clock import FakeClock
from snapslide.core.config import AppConfig, ControlConfig, DetectorConfig, GestureMode
from snapslide.core.engine import SnapSlideEngine
from snapslide.core.events import ActionTriggered, SlideAction
from snapslide.output.dry_run import DryRunController

_FIXTURE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_fixtures.py"
_spec = importlib.util.spec_from_file_location("generate_fixtures", _FIXTURE_SCRIPT)
assert _spec is not None and _spec.loader is not None
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)


def _overlay(base: np.ndarray, ev: np.ndarray, t_s: float, sr: int) -> None:
    idx = round(t_s * sr)
    end = min(base.shape[0], idx + ev.shape[0])
    base[idx:end] = np.clip(base[idx:end] + ev[: end - idx], -1.0, 1.0)


def test_engine_mixed_presentation_stream() -> None:
    sr = 48000
    mixed = _gen.make_noise_floor(6.5, sr, rms=0.002, seed=9)
    _overlay(mixed, _gen.make_speech_burst(sr, seed=90), 0.6, sr)
    _overlay(mixed, _gen.make_snap_event(sr, peak_amp=0.52, seed=91), 1.4, sr)
    _overlay(mixed, _gen.make_desk_thud(sr, seed=92), 2.5, sr)
    _overlay(mixed, _gen.make_snap_event(sr, peak_amp=0.45, seed=93), 3.4, sr)
    _overlay(mixed, _gen.make_speech_burst(sr, seed=94), 4.2, sr)
    _overlay(mixed, _gen.make_snap_event(sr, peak_amp=0.50, reverb=True, seed=95), 5.2, sr)

    clk = FakeClock()
    ctrl = DryRunController()
    cfg = AppConfig(control=ControlConfig(gesture_mode=GestureMode.SINGLE_ONLY, cooldown_ms=600.0))
    engine = SnapSlideEngine(cfg, controller=ctrl, clock=clk)

    chunk_size = 256
    for start in range(0, mixed.shape[0], chunk_size):
        chunk = mixed[start : start + chunk_size]
        clk.advance_ms((chunk.shape[0] / sr) * 1000.0)
        engine.process_audio_chunk(chunk, sr, clk.monotonic_ns())

    assert ctrl.actions == [SlideAction.NEXT, SlideAction.NEXT, SlideAction.NEXT]
    assert engine.state == EngineState.ARMED


def test_engine_vision_gate_blocks_when_false() -> None:
    sr = 48000
    audio = _gen.make_noise_floor(2.5, sr, seed=1)
    _overlay(audio, _gen.make_snap_event(sr, peak_amp=0.55, seed=10), 1.0, sr)

    clk = FakeClock()
    ctrl = DryRunController()
    cfg = AppConfig(detector=DetectorConfig(vision_gate_enabled=True))
    engine = SnapSlideEngine(cfg, controller=ctrl, clock=clk, vision_gate=lambda _ts: False)

    for start in range(0, audio.shape[0], 256):
        chunk = audio[start : start + 256]
        clk.advance_ms((chunk.shape[0] / sr) * 1000.0)
        engine.process_audio_chunk(chunk, sr, clk.monotonic_ns())

    assert ctrl.actions == []


def test_engine_double_snap_triggers_previous() -> None:
    sr = 48000
    audio = _gen.make_noise_floor(2.5, sr, seed=1)
    _overlay(audio, _gen.make_snap_event(sr, peak_amp=0.55, seed=10), 0.9, sr)
    _overlay(audio, _gen.make_snap_event(sr, peak_amp=0.55, seed=11), 1.13, sr)

    clk = FakeClock()
    ctrl = DryRunController()
    cfg = AppConfig(
        control=ControlConfig(
            gesture_mode=GestureMode.SINGLE_AND_DOUBLE,
            double_snap_min_gap_ms=110.0,
            double_snap_window_ms=380.0,
            cooldown_ms=500.0,
        )
    )
    engine = SnapSlideEngine(cfg, controller=ctrl, clock=clk)
    actions_seen: list[ActionTriggered] = []
    engine.add_listener(
        lambda e: actions_seen.append(e) if isinstance(e, ActionTriggered) else None
    )

    for start in range(0, audio.shape[0], 256):
        chunk = audio[start : start + 256]
        clk.advance_ms((chunk.shape[0] / sr) * 1000.0)
        engine.process_audio_chunk(chunk, sr, clk.monotonic_ns())

    assert ctrl.actions == [SlideAction.PREVIOUS]
    assert len(actions_seen) == 1
