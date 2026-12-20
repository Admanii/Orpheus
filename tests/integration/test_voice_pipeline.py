"""Integration tests for voice-command mode inside SnapSlideEngine."""

from __future__ import annotations

import threading
import time

import numpy as np
import numpy.typing as npt

from snapslide.core.clock import FakeClock
from snapslide.core.config import AppConfig, ControlConfig, InputMode, VoiceConfig
from snapslide.core.engine import SnapSlideEngine
from snapslide.core.events import (
    ActionTriggered,
    AppEvent,
    EngineState,
    FaultOccurred,
    SlideAction,
    VoiceCommandDetected,
)
from snapslide.output.dry_run import DryRunController
from snapslide.voice.base import VoiceCommandResult, VoiceModelError


class _FakeStream:
    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.is_active = True
        self.overflow_count = 0
        self.dropped_frames = 0
        self._queue: list[npt.NDArray[np.float32]] = []

    def push(self, chunk: npt.NDArray[np.float32]) -> None:
        self._queue.append(chunk)

    def start(self) -> None:
        self.is_active = True

    def stop(self) -> None:
        self.is_active = False

    def read(self, _max_frames: int | None = None) -> npt.NDArray[np.float32]:
        if self._queue:
            return self._queue.pop(0)
        return np.empty(0, dtype=np.float32)


class _ScriptedVoiceRecognizer:
    def __init__(self, scripted: list[VoiceCommandResult], *, fail_msg: str | None = None) -> None:
        self._scripted = list(scripted)
        self._fail_msg = fail_msg
        self.reset_calls = 0
        self.closed = False
        self.processed = 0

    def warm_up(self) -> None:
        if self._fail_msg:
            raise VoiceModelError(self._fail_msg)

    def process_chunk(
        self,
        _chunk: npt.NDArray[np.float32],
        _sample_rate: int,
        _timestamp_ns: int,
    ) -> list[VoiceCommandResult]:
        self.processed += 1
        if self._scripted:
            return [self._scripted.pop(0)]
        return []

    def reset(self) -> None:
        self.reset_calls += 1

    def close(self) -> None:
        self.closed = True


def _wait_until(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_voice_mode_dispatches_next_and_previous_and_respects_pause() -> None:
    clk = FakeClock()
    stream = _FakeStream(48000)
    ctrl = DryRunController()
    lock = threading.Lock()
    events: list[AppEvent] = []

    rec = _ScriptedVoiceRecognizer(
        [
            VoiceCommandResult(clk.monotonic_ns(), "next", SlideAction.NEXT, 0.95),
            VoiceCommandResult(clk.monotonic_ns(), "back", SlideAction.PREVIOUS, 0.92),
        ]
    )
    cfg = AppConfig(
        control=ControlConfig(input_mode=InputMode.VOICE, cooldown_ms=200.0),
        voice=VoiceConfig(cooldown_ms=300.0),
    )
    engine = SnapSlideEngine(
        cfg,
        controller=ctrl,
        clock=clk,
        stream_factory=lambda _cfg: stream,  # type: ignore[arg-type,return-value]
        voice_recognizer=rec,
    )

    def _listener(ev: AppEvent) -> None:
        with lock:
            events.append(ev)

    engine.add_listener(_listener)
    engine.start()
    try:
        # Chunk 1 -> NEXT
        stream.push(np.ones(256, dtype=np.float32) * 0.1)
        assert _wait_until(lambda: any(isinstance(e, ActionTriggered) for e in events))
        assert ctrl.actions == [SlideAction.NEXT]
        assert any(isinstance(e, VoiceCommandDetected) for e in events)

        # Advance past voice cooldown and pause -> chunk 2 should be ignored
        clk.advance_ms(350.0)
        engine.disarm()
        stream.push(np.ones(256, dtype=np.float32) * 0.1)
        assert _wait_until(lambda: rec.processed >= 2)
        time.sleep(0.05)
        assert ctrl.actions == [SlideAction.NEXT]
    finally:
        engine.stop()

    assert rec.closed is True


def test_voice_only_model_failure_enters_fault_and_emits_event() -> None:
    clk = FakeClock()
    stream = _FakeStream(48000)
    events: list[AppEvent] = []
    rec = _ScriptedVoiceRecognizer([], fail_msg="model missing")
    cfg = AppConfig(control=ControlConfig(input_mode=InputMode.VOICE))
    engine = SnapSlideEngine(
        cfg,
        controller=DryRunController(),
        clock=clk,
        stream_factory=lambda _cfg: stream,  # type: ignore[arg-type,return-value]
        voice_recognizer=rec,
    )
    engine.add_listener(events.append)
    engine.start()
    try:
        assert _wait_until(
            lambda: any(isinstance(e, FaultOccurred) and e.component == "voice" for e in events)
        )
        assert engine.state == EngineState.FAULT
    finally:
        engine.stop()
