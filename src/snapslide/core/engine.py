"""Runtime engine orchestrating audio capture, DSP detection, state machine, and output."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from snapslide.audio.capture import AudioCaptureStream
from snapslide.audio.device import AudioDeviceError
from snapslide.control.gesture_mapper import GestureMapper, build_controller
from snapslide.control.state_machine import SnapStateMachine
from snapslide.core.clock import Clock, SystemClock
from snapslide.core.config import AppConfig, InputMode, OutputBackend
from snapslide.core.events import (
    ActionTriggered,
    AppEvent,
    EngineState,
    FaultOccurred,
    SnapDetected,
    StateChanged,
    VoiceCommandDetected,
)
from snapslide.detection.base import DetectionResult
from snapslide.detection.dsp import DSPSnapDetector
from snapslide.output.base import SlideController
from snapslide.voice.base import VoiceModelError, VoiceRecognizer
from snapslide.voice.vosk_recognizer import VoskVoiceRecognizer

logger = logging.getLogger(__name__)

EventListener = Callable[[AppEvent], None]
VisionGate = Callable[[int], bool]
VoiceChunk = tuple[npt.NDArray[np.float32], int, int]

_RECONNECT_BACKOFF_S = (1.0, 2.0, 5.0, 10.0)


class SnapSlideEngine:
    """Thread-safe lifecycle coordinator for real-time snap-to-slide control."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        controller: SlideController | None = None,
        clock: Clock | None = None,
        stream_factory: Callable[[AppConfig], AudioCaptureStream] | None = None,
        voice_recognizer: VoiceRecognizer | None = None,
        vision_gate: VisionGate | None = None,
        include_rejected_logs: bool = False,
    ) -> None:
        self._config = config or AppConfig()
        self._clock: Clock = clock or SystemClock()
        self._detector = DSPSnapDetector(self._config.detector)
        self._state_machine = SnapStateMachine(self._config.control, clock=self._clock)
        active_controller = controller or build_controller(self._config.control.output_backend)
        self._mapper = GestureMapper(active_controller, self._config.control)
        self._stream_factory = stream_factory or self._default_stream_factory
        self._injected_voice_recognizer = voice_recognizer
        self._voice_recognizer: VoiceRecognizer | None = None
        self._voice_queue: queue.Queue[VoiceChunk | None] | None = None
        self._voice_stop_event = threading.Event()
        self._voice_thread: threading.Thread | None = None
        self._voice_faulted = False
        self._vision_gate = vision_gate
        self._include_rejected_logs = include_rejected_logs

        self._lock = threading.RLock()
        self._listeners: list[EventListener] = []
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._stream: AudioCaptureStream | None = None
        self._last_overrun_log_ns = 0
        self._last_seen_overflows = 0

    @staticmethod
    def _default_stream_factory(cfg: AppConfig) -> AudioCaptureStream:
        return AudioCaptureStream(
            device_selector=cfg.audio.device,
            target_block_ms=cfg.audio.target_block_ms,
            ring_buffer_seconds=cfg.audio.ring_buffer_seconds,
            preferred_sample_rate=cfg.audio.preferred_sample_rate,
        )

    @property
    def state(self) -> EngineState:
        with self._lock:
            return self._state_machine.state

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def add_listener(self, listener: EventListener) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: EventListener) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _emit(self, event: AppEvent) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception as exc:
                logger.debug("Event listener error: %s", exc)

    def _dispatch_events(self, events: list[AppEvent]) -> None:
        for ev in events:
            if isinstance(ev, ActionTriggered):
                with self._lock:
                    dispatched = self._mapper.dispatch(ev)
                self._emit(dispatched)
            else:
                if (
                    isinstance(ev, StateChanged)
                    and ev.current == EngineState.ARMED
                    and ev.previous != EngineState.COOLDOWN
                ):
                    self._reset_voice_recognizer()
                self._emit(ev)

    def _voice_enabled(self) -> bool:
        return self._config.control.input_mode in (InputMode.VOICE, InputMode.HYBRID)

    def _reset_voice_recognizer(self) -> None:
        with self._lock:
            rec = self._voice_recognizer
            q = self._voice_queue
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if rec is not None:
            rec.reset()

    def _enqueue_voice_chunk(
        self,
        chunk: npt.NDArray[np.float32],
        sample_rate: int,
        timestamp_ns: int,
    ) -> None:
        with self._lock:
            q = self._voice_queue
        if q is None:
            return
        item: VoiceChunk = (chunk.copy(), sample_rate, timestamp_ns)
        try:
            q.put_nowait(item)
        except queue.Full:
            # Drop oldest chunk so real-time audio never blocks or grows memory.
            with contextlib.suppress(queue.Empty):
                q.get_nowait()
            with contextlib.suppress(queue.Full):
                q.put_nowait(item)

    def _start_voice_worker(self) -> None:
        with self._lock:
            if not self._voice_enabled():
                return
            if self._voice_thread is not None and self._voice_thread.is_alive():
                return
            recognizer = self._injected_voice_recognizer or VoskVoiceRecognizer(self._config.voice)
            self._voice_recognizer = recognizer
            self._voice_queue = queue.Queue(maxsize=self._config.voice.max_queue_chunks)
            self._voice_stop_event.clear()
            self._voice_faulted = False
            thread = threading.Thread(
                target=self._run_voice_loop,
                args=(recognizer, self._voice_queue),
                name="snapslide-voice",
                daemon=True,
            )
            self._voice_thread = thread
        thread.start()

    def _stop_voice_worker(self, timeout_s: float = 2.0) -> None:
        self._voice_stop_event.set()
        with self._lock:
            q = self._voice_queue
            thread = self._voice_thread
            recognizer = self._voice_recognizer
            self._voice_queue = None
            self._voice_thread = None
            self._voice_recognizer = None
            self._voice_faulted = False
        if q is not None:
            with contextlib.suppress(queue.Full):
                q.put_nowait(None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        if recognizer is not None:
            recognizer.close()

    def _run_voice_loop(
        self,
        recognizer: VoiceRecognizer,
        work_queue: queue.Queue[VoiceChunk | None],
    ) -> None:
        warm_up = getattr(recognizer, "warm_up", None)
        if callable(warm_up):
            try:
                warm_up()
            except (VoiceModelError, Exception) as exc:
                self._handle_voice_fault(str(exc))
                return

        while not self._voice_stop_event.is_set():
            try:
                item = work_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            chunk, sample_rate, ts_ns = item
            try:
                results = recognizer.process_chunk(chunk, sample_rate, ts_ns)
            except VoiceModelError as exc:
                self._handle_voice_fault(str(exc))
                return
            except Exception as exc:
                logger.warning("Voice recognizer error: %s", exc)
                continue

            for res in results:
                voice_ev = VoiceCommandDetected(
                    timestamp_ns=res.timestamp_ns,
                    phrase=res.phrase,
                    action=res.action,
                    confidence=res.confidence,
                    is_partial=res.is_partial,
                )
                self._emit(voice_ev)
                with self._lock:
                    cooldown_ms = self._config.voice.cooldown_ms
                    sm_events = self._state_machine.on_voice_command(
                        res.action,
                        res.timestamp_ns,
                        cooldown_ms=cooldown_ms,
                    )
                self._dispatch_events(sm_events)

    def _handle_voice_fault(self, message: str) -> None:
        logger.error("Voice mode fault: %s", message)
        with self._lock:
            voice_only = self._config.control.input_mode == InputMode.VOICE
            if voice_only:
                self._voice_faulted = True
                fault_events = self._state_machine.enter_fault(message)
            else:
                fault_events = []
        self._dispatch_events(fault_events)
        self._emit(
            FaultOccurred(
                timestamp_ns=self._clock.monotonic_ns(),
                component="voice",
                message=message,
                recoverable=False,
            )
        )

    def toggle_armed(self) -> None:
        with self._lock:
            events = self._state_machine.toggle_armed()
        self._dispatch_events(events)

    def arm(self) -> None:
        with self._lock:
            events = self._state_machine.arm()
        self._dispatch_events(events)

    def disarm(self) -> None:
        with self._lock:
            events = self._state_machine.disarm()
        self._dispatch_events(events)

    def set_output_backend(self, backend: OutputBackend) -> None:
        with self._lock:
            self._config = self._config.model_copy(
                update={
                    "control": self._config.control.model_copy(update={"output_backend": backend})
                }
            )
            self._mapper.set_controller(build_controller(backend))

    def update_config(self, config: AppConfig, *, reopen_stream: bool = False) -> None:
        restart_voice = False
        with self._lock:
            prev_mode = self._config.control.input_mode
            prev_voice = self._config.voice
            self._config = config
            self._detector.update_config(config.detector)
            self._state_machine.update_config(config.control)
            self._mapper.update_config(config.control)
            stream = self._stream
            self._stream = None if reopen_stream else stream
            if self.is_running and (
                prev_mode != config.control.input_mode or prev_voice != config.voice
            ):
                restart_voice = True
        if restart_voice:
            self._stop_voice_worker()
            if self._voice_enabled():
                self._start_voice_worker()
        if reopen_stream and stream is not None:
            stream.stop()

    def process_audio_chunk(
        self,
        chunk: npt.NDArray[np.float32],
        sample_rate: int,
        timestamp_ns: int | None = None,
    ) -> list[AppEvent]:
        """Process a chunk synchronously (used by both the worker loop and tests)."""
        now_ns = self._clock.monotonic_ns() if timestamp_ns is None else timestamp_ns
        emitted: list[AppEvent] = []

        with self._lock:
            input_mode = self._config.control.input_mode
            run_dsp = input_mode != InputMode.VOICE
            send_voice = input_mode in (InputMode.VOICE, InputMode.HYBRID)

        if send_voice:
            self._enqueue_voice_chunk(chunk, sample_rate, now_ns)

        results: list[DetectionResult] = []
        if run_dsp:
            with self._lock:
                results = self._detector.process_chunk(
                    chunk,
                    sample_rate,
                    now_ns,
                    include_rejected=self._include_rejected_logs,
                )

        for res in results:
            if not res.accepted:
                if self._include_rejected_logs:
                    logger.debug(
                        "Rejected transient gate=%s snr=%.1f crest=%.2f hf_lf=%.2f peak=%.3f",
                        res.failed_gate,
                        res.metrics.snr_db,
                        res.metrics.crest_factor,
                        res.metrics.hf_lf_ratio,
                        res.metrics.peak_abs,
                    )
                continue

            if (
                self._vision_gate is not None
                and self._config.detector.vision_gate_enabled
                and not self._vision_gate(res.timestamp_ns)
            ):
                logger.debug("Audio snap rejected by vision gate.")
                continue

            snap_ev = SnapDetected(
                timestamp_ns=res.timestamp_ns,
                confidence=res.confidence,
                metrics=res.metrics,
            )
            emitted.append(snap_ev)
            self._emit(snap_ev)

            with self._lock:
                sm_events = self._state_machine.on_snap(res.timestamp_ns)
            for ev in sm_events:
                if isinstance(ev, ActionTriggered):
                    with self._lock:
                        ev = self._mapper.dispatch(ev)
                emitted.append(ev)
                self._emit(ev)

        with self._lock:
            tick_events = self._state_machine.tick(now_ns)
        for ev in tick_events:
            if isinstance(ev, ActionTriggered):
                with self._lock:
                    ev = self._mapper.dispatch(ev)
            emitted.append(ev)
            self._emit(ev)

        return emitted

    def start(self) -> None:
        """Start the background capture, DSP, and optional voice worker threads."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._start_voice_worker()
        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name="snapslide-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self, timeout_s: float = 3.0) -> None:
        """Request graceful stop, close stream, join workers, release output."""
        self._stop_event.set()
        with self._lock:
            stream = self._stream
            self._stream = None
        if stream is not None:
            stream.stop()
        worker = self._worker_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=timeout_s)
        self._worker_thread = None
        self._stop_voice_worker(timeout_s=min(timeout_s, 2.0))
        with self._lock:
            self._mapper.close()

    def _open_stream(self) -> AudioCaptureStream:
        with self._lock:
            cfg = self._config
        stream = self._stream_factory(cfg)
        stream.start()
        with self._lock:
            self._stream = stream
            self._last_seen_overflows = 0
        self._detector.reset()
        self._reset_voice_recognizer()
        return stream

    def _run_loop(self) -> None:
        backoff_idx = 0
        while not self._stop_event.is_set():
            try:
                stream = self._open_stream()
                backoff_idx = 0
                with self._lock:
                    rec_events = (
                        [] if self._voice_faulted else self._state_machine.recover_from_fault()
                    )
                self._dispatch_events(rec_events)
            except (AudioDeviceError, OSError, RuntimeError) as exc:
                delay = _RECONNECT_BACKOFF_S[min(backoff_idx, len(_RECONNECT_BACKOFF_S) - 1)]
                backoff_idx += 1
                logger.warning("Audio open failed (%s); retrying in %.1fs.", exc, delay)
                with self._lock:
                    fault_events = self._state_machine.enter_fault(str(exc))
                self._dispatch_events(fault_events)
                self._emit(
                    FaultOccurred(
                        timestamp_ns=self._clock.monotonic_ns(),
                        component="audio",
                        message=str(exc),
                        recoverable=True,
                    )
                )
                self._stop_event.wait(delay)
                continue

            while not self._stop_event.is_set():
                with self._lock:
                    if self._stream is not stream:
                        break
                if not stream.is_active:
                    logger.warning("Audio stream became inactive; reconnecting.")
                    stream.stop()
                    with self._lock:
                        fault_events = self._state_machine.enter_fault("stream_disconnected")
                    self._dispatch_events(fault_events)
                    break

                overflows = stream.overflow_count
                now_ns = self._clock.monotonic_ns()
                if (
                    overflows > self._last_seen_overflows
                    and (now_ns - self._last_overrun_log_ns) > 5_000_000_000
                ):
                    logger.warning(
                        "Audio input overflows detected (+%d, dropped=%d frames)",
                        overflows - self._last_seen_overflows,
                        stream.dropped_frames,
                    )
                    self._last_seen_overflows = overflows
                    self._last_overrun_log_ns = now_ns

                chunk = stream.read()
                if chunk.size > 0:
                    self.process_audio_chunk(chunk, stream.sample_rate, now_ns)
                else:
                    # Tick state machine for double-snap timeout / cooldown expiry.
                    with self._lock:
                        tick_events = self._state_machine.tick(now_ns)
                    self._dispatch_events(tick_events)
                    time.sleep(0.004)

            stream.stop()
