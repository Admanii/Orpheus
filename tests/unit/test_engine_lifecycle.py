"""Unit tests for SnapSlideEngine lifecycle, controls, fault recovery, and listeners."""

from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np

from snapslide.audio.device import AudioDeviceError
from snapslide.core.config import AppConfig, ControlConfig, InputMode, OutputBackend
from snapslide.core.engine import SnapSlideEngine
from snapslide.core.events import AppEvent, EngineState, FaultOccurred
from snapslide.output.dry_run import DryRunController


class _FakeStream:
    def __init__(
        self, chunks: list[np.ndarray], *, sample_rate: int = 48000, overflow_count: int = 0
    ) -> None:
        self._chunks: Iterator[np.ndarray] = iter(chunks)
        self.sample_rate = sample_rate
        self.overflow_count = overflow_count
        self.dropped_frames = 0
        self.is_active = False
        self.stopped = False

    def start(self) -> None:
        self.is_active = True

    def stop(self) -> None:
        self.is_active = False
        self.stopped = True

    def read(self) -> np.ndarray:
        try:
            return next(self._chunks)
        except StopIteration:
            return np.empty(0, dtype=np.float32)


def test_engine_controls_listeners_and_backend_switch() -> None:
    ctrl = DryRunController()
    engine = SnapSlideEngine(AppConfig(), controller=ctrl)
    seen: list[AppEvent] = []

    def listener(ev: AppEvent) -> None:
        seen.append(ev)

    engine.add_listener(listener)
    engine.disarm()
    assert engine.state == EngineState.DISARMED
    engine.arm()
    assert engine.state == EngineState.ARMED
    engine.toggle_armed()
    assert engine.state == EngineState.DISARMED
    assert len(seen) == 3

    engine.remove_listener(listener)
    engine.arm()
    assert len(seen) == 3

    engine.set_output_backend(OutputBackend.DRY_RUN)
    assert engine.config.control.output_backend == OutputBackend.DRY_RUN

    new_cfg = AppConfig(control=ControlConfig(cooldown_ms=800.0))
    engine.update_config(new_cfg)
    assert engine.config.control.cooldown_ms == 800.0
    engine.stop()


def test_engine_worker_processes_stream_and_stops_cleanly() -> None:
    fake = _FakeStream([np.zeros(512, dtype=np.float32)], overflow_count=2)
    cfg = AppConfig(control=ControlConfig(input_mode=InputMode.SNAP))
    engine = SnapSlideEngine(
        cfg,
        controller=DryRunController(),
        stream_factory=lambda _cfg: fake,  # type: ignore[arg-type,return-value]
    )
    engine.start()
    time.sleep(0.05)
    assert engine.is_running is True
    engine.stop()
    assert engine.is_running is False
    assert fake.stopped is True


def test_engine_enters_fault_when_audio_open_fails() -> None:
    faults: list[FaultOccurred] = []

    def failing_factory(_cfg: AppConfig) -> _FakeStream:
        raise AudioDeviceError("mic unplugged")

    cfg = AppConfig(control=ControlConfig(input_mode=InputMode.SNAP))
    engine = SnapSlideEngine(
        cfg,
        controller=DryRunController(),
        stream_factory=failing_factory,  # type: ignore[arg-type]
    )
    engine.add_listener(lambda e: faults.append(e) if isinstance(e, FaultOccurred) else None)
    engine.start()
    time.sleep(0.08)
    assert engine.state == EngineState.FAULT
    assert len(faults) >= 1
    engine.stop()
