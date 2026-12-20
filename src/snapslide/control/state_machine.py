"""Deterministic gesture state machine with injected monotonic clock."""

from __future__ import annotations

from snapslide.core.clock import Clock, SystemClock, ms_to_ns, ns_to_ms
from snapslide.core.config import ControlConfig, GestureMode
from snapslide.core.events import ActionTriggered, AppEvent, EngineState, SlideAction, StateChanged


class SnapStateMachine:
    """Translates accepted snap timestamps into debounced slide actions."""

    def __init__(
        self,
        config: ControlConfig | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self._config = config or ControlConfig()
        self._clock: Clock = clock or SystemClock()
        self._state: EngineState = (
            EngineState.ARMED if self._config.start_armed else EngineState.DISARMED
        )
        self._cooldown_start_ns: int = 0
        self._active_cooldown_ms: float = self._config.cooldown_ms
        self._first_snap_ns: int = 0
        self._last_peak_ns: int = 0
        self._resume_armed_after_fault: bool = True

    @property
    def state(self) -> EngineState:
        return self._state

    @property
    def config(self) -> ControlConfig:
        return self._config

    def update_config(self, config: ControlConfig) -> None:
        self._config = config

    def _transition(self, target: EngineState, now_ns: int, reason: str = "") -> list[AppEvent]:
        if target == self._state:
            return []
        prev = self._state
        self._state = target
        return [StateChanged(timestamp_ns=now_ns, previous=prev, current=target, reason=reason)]

    def arm(self, reason: str = "user_arm") -> list[AppEvent]:
        now = self._clock.monotonic_ns()
        self._resume_armed_after_fault = True
        return self._transition(EngineState.ARMED, now, reason=reason)

    def disarm(self, reason: str = "user_pause") -> list[AppEvent]:
        now = self._clock.monotonic_ns()
        self._resume_armed_after_fault = False
        return self._transition(EngineState.DISARMED, now, reason=reason)

    def toggle_armed(self) -> list[AppEvent]:
        if self._state in (EngineState.ARMED, EngineState.COOLDOWN, EngineState.PENDING_DOUBLE):
            return self.disarm(reason="hotkey_toggle")
        return self.arm(reason="hotkey_toggle")

    def start_calibration(self) -> list[AppEvent]:
        now = self._clock.monotonic_ns()
        return self._transition(EngineState.CALIBRATING, now, reason="calibration_start")

    def finish_calibration(self, *, resume_armed: bool = True) -> list[AppEvent]:
        now = self._clock.monotonic_ns()
        target = EngineState.ARMED if resume_armed else EngineState.DISARMED
        return self._transition(target, now, reason="calibration_complete")

    def enter_fault(self, reason: str = "audio_fault") -> list[AppEvent]:
        now = self._clock.monotonic_ns()
        if self._state != EngineState.FAULT:
            self._resume_armed_after_fault = self._state in (
                EngineState.ARMED,
                EngineState.COOLDOWN,
                EngineState.PENDING_DOUBLE,
            )
        return self._transition(EngineState.FAULT, now, reason=reason)

    def recover_from_fault(self) -> list[AppEvent]:
        if self._state != EngineState.FAULT:
            return []
        now = self._clock.monotonic_ns()
        target = EngineState.ARMED if self._resume_armed_after_fault else EngineState.DISARMED
        return self._transition(target, now, reason="audio_recovered")

    def _emit_action(
        self,
        action: SlideAction,
        now_ns: int,
        origin_ns: int,
        *,
        cooldown_ms: float | None = None,
    ) -> list[AppEvent]:
        events: list[AppEvent] = []
        self._cooldown_start_ns = now_ns
        self._active_cooldown_ms = (
            self._config.cooldown_ms if cooldown_ms is None else max(0.0, cooldown_ms)
        )
        latency_ms = max(0.0, ns_to_ms(now_ns - origin_ns))
        events.extend(self._transition(EngineState.COOLDOWN, now_ns, reason=f"emit_{action.value}"))
        events.append(
            ActionTriggered(
                timestamp_ns=now_ns,
                action=action,
                executed=False,
                latency_ms=latency_ms,
            )
        )
        return events

    def on_snap(self, timestamp_ns: int | None = None) -> list[AppEvent]:
        """Handle an accepted snap event and return emitted state/action events."""
        now_ns = self._clock.monotonic_ns() if timestamp_ns is None else timestamp_ns
        events = self.tick(now_ns)

        if self._state == EngineState.ARMED:
            if self._config.gesture_mode == GestureMode.SINGLE_ONLY:
                events.extend(self._emit_action(SlideAction.NEXT, now_ns, now_ns))
            else:
                self._first_snap_ns = now_ns
                self._last_peak_ns = now_ns
                events.extend(
                    self._transition(EngineState.PENDING_DOUBLE, now_ns, reason="first_snap")
                )
            return events

        if self._state == EngineState.PENDING_DOUBLE:
            elapsed_ns = now_ns - self._first_snap_ns
            min_gap_ns = ms_to_ns(self._config.double_snap_min_gap_ms)
            window_ns = ms_to_ns(self._config.double_snap_window_ms)
            if elapsed_ns < min_gap_ns:
                return events  # Ignore echo/reverb bounce.
            if elapsed_ns <= window_ns:
                events.extend(self._emit_action(SlideAction.PREVIOUS, now_ns, self._first_snap_ns))
            return events

        # In DISARMED, CALIBRATING, COOLDOWN, or FAULT: ignore snap.
        return events

    def on_voice_command(
        self,
        action: SlideAction,
        timestamp_ns: int | None = None,
        *,
        cooldown_ms: float | None = None,
    ) -> list[AppEvent]:
        """Handle a recognized voice command and emit a slide action immediately."""
        now_ns = self._clock.monotonic_ns() if timestamp_ns is None else timestamp_ns
        events = self.tick(now_ns)

        if self._state in (EngineState.ARMED, EngineState.PENDING_DOUBLE):
            events.extend(self._emit_action(action, now_ns, now_ns, cooldown_ms=cooldown_ms))
            return events

        # In DISARMED, CALIBRATING, COOLDOWN, or FAULT: ignore command.
        return events

    def tick(self, now_ns: int | None = None) -> list[AppEvent]:
        """Advance time-based transitions (cooldown expiry, single-snap timeout)."""
        current_ns = self._clock.monotonic_ns() if now_ns is None else now_ns
        if self._state == EngineState.COOLDOWN:
            if (current_ns - self._cooldown_start_ns) >= ms_to_ns(self._active_cooldown_ms):
                return self._transition(EngineState.ARMED, current_ns, reason="cooldown_expired")
            return []

        if self._state == EngineState.PENDING_DOUBLE:
            if (current_ns - self._first_snap_ns) >= ms_to_ns(self._config.double_snap_window_ms):
                return self._emit_action(SlideAction.NEXT, current_ns, self._first_snap_ns)
            return []

        return []
