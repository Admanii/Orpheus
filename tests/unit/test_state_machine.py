"""Unit tests for the deterministic gesture state machine."""

from __future__ import annotations

from snapslide.control.state_machine import SnapStateMachine
from snapslide.core.clock import FakeClock
from snapslide.core.config import ControlConfig, GestureMode
from snapslide.core.events import ActionTriggered, EngineState, SlideAction


def test_single_only_triggers_next_and_respects_cooldown() -> None:
    clk = FakeClock()
    cfg = ControlConfig(gesture_mode=GestureMode.SINGLE_ONLY, cooldown_ms=600.0)
    sm = SnapStateMachine(cfg, clock=clk)
    assert sm.state == EngineState.ARMED

    events = sm.on_snap()
    actions = [e for e in events if isinstance(e, ActionTriggered)]
    assert len(actions) == 1
    assert actions[0].action == SlideAction.NEXT
    assert sm.state == EngineState.COOLDOWN

    clk.advance_ms(599.0)
    assert sm.on_snap() == []
    assert sm.state == EngineState.COOLDOWN

    clk.advance_ms(2.0)
    assert sm.tick()
    assert sm.state == EngineState.ARMED

    events2 = sm.on_snap()
    assert any(isinstance(e, ActionTriggered) and e.action == SlideAction.NEXT for e in events2)


def test_single_and_double_mode_boundaries() -> None:
    clk = FakeClock()
    cfg = ControlConfig(
        gesture_mode=GestureMode.SINGLE_AND_DOUBLE,
        double_snap_min_gap_ms=110.0,
        double_snap_window_ms=380.0,
        cooldown_ms=500.0,
    )
    sm = SnapStateMachine(cfg, clock=clk)

    # 1st snap -> PENDING_DOUBLE
    sm.on_snap()
    assert sm.state == EngineState.PENDING_DOUBLE

    # Echo inside min_gap -> ignored
    clk.advance_ms(109.0)
    assert sm.on_snap() == []
    assert sm.state == EngineState.PENDING_DOUBLE

    # 2nd snap inside window -> PREVIOUS
    clk.advance_ms(100.0)  # total 209 ms
    events = sm.on_snap()
    actions = [e for e in events if isinstance(e, ActionTriggered)]
    assert len(actions) == 1
    assert actions[0].action == SlideAction.PREVIOUS
    assert sm.state == EngineState.COOLDOWN

    # Cooldown expires
    clk.advance_ms(500.0)
    sm.tick()
    assert sm.state == EngineState.ARMED

    # Single snap times out -> NEXT
    sm.on_snap()
    clk.advance_ms(379.0)
    assert sm.tick() == []
    assert sm.state == EngineState.PENDING_DOUBLE
    clk.advance_ms(2.0)
    timeout_events = sm.tick()
    timeout_actions = [e for e in timeout_events if isinstance(e, ActionTriggered)]
    assert len(timeout_actions) == 1
    assert timeout_actions[0].action == SlideAction.NEXT
    assert sm.state == EngineState.COOLDOWN


def test_disarm_calibration_and_fault_recovery() -> None:
    clk = FakeClock()
    sm = SnapStateMachine(ControlConfig(start_armed=True), clock=clk)

    sm.disarm()
    assert sm.state == EngineState.DISARMED
    assert sm.on_snap() == []

    sm.start_calibration()
    assert sm.state == EngineState.CALIBRATING
    assert sm.on_snap() == []
    sm.finish_calibration(resume_armed=True)
    assert sm.state == EngineState.ARMED

    sm.enter_fault("unplugged")
    assert sm.state == EngineState.FAULT
    assert sm.on_snap() == []
    sm.recover_from_fault()
    assert sm.state == EngineState.ARMED


def test_voice_command_immediate_supersedes_pending_double_and_uses_override_cooldown() -> None:
    clk = FakeClock()
    cfg = ControlConfig(
        gesture_mode=GestureMode.SINGLE_AND_DOUBLE,
        cooldown_ms=500.0,
        double_snap_window_ms=380.0,
    )
    sm = SnapStateMachine(cfg, clock=clk)

    # Disarmed ignores voice commands.
    sm.disarm()
    assert sm.on_voice_command(SlideAction.NEXT, cooldown_ms=1200.0) == []
    sm.arm()

    # Pending double-snap is superseded by an immediate voice command.
    sm.on_snap()
    assert sm.state == EngineState.PENDING_DOUBLE
    events = sm.on_voice_command(SlideAction.PREVIOUS, cooldown_ms=1200.0)
    actions = [e for e in events if isinstance(e, ActionTriggered)]
    assert len(actions) == 1
    assert actions[0].action == SlideAction.PREVIOUS
    assert sm.state == EngineState.COOLDOWN

    # Still in cooldown at 600 ms (beyond snap cooldown of 500 ms).
    clk.advance_ms(600.0)
    assert sm.tick() == []
    assert sm.state == EngineState.COOLDOWN

    # Expires at 1200 ms.
    clk.advance_ms(600.0)
    assert sm.tick()
    assert sm.state == EngineState.ARMED

    # If paused prior to fault, recover back to DISARMED.
    sm.disarm()
    sm.enter_fault("unplugged")
    sm.recover_from_fault()
    assert sm.state == EngineState.DISARMED
