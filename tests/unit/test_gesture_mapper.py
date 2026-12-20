"""Unit tests for foreground allowlist gating and gesture dispatching."""

from __future__ import annotations

from snapslide.control.gesture_mapper import GestureMapper
from snapslide.core.config import ControlConfig
from snapslide.core.events import ActionTriggered, SlideAction
from snapslide.output.dry_run import DryRunController
from snapslide.output.foreground import is_window_allowed


def test_window_allowlist_matching() -> None:
    assert is_window_allowed("Anything", []) is True
    assert is_window_allowed("My Talk.pptx - PowerPoint", ["powerpoint", "slides"]) is True
    assert is_window_allowed("Visual Studio Code", ["powerpoint", "google slides"]) is False


def test_gesture_mapper_executes_and_suppresses() -> None:
    ctrl = DryRunController()
    cfg = ControlConfig(foreground_allowlist=["PowerPoint"])
    title = "Presentation.pptx - PowerPoint"
    mapper = GestureMapper(ctrl, cfg, window_title_provider=lambda: title)

    ev = ActionTriggered(timestamp_ns=100, action=SlideAction.NEXT, executed=False, latency_ms=12.0)
    res_ok = mapper.dispatch(ev)
    assert res_ok.executed is True
    assert res_ok.backend == "dry_run"
    assert ctrl.actions == [SlideAction.NEXT]

    title = "Discord"
    res_blocked = mapper.dispatch(ev)
    assert res_blocked.executed is False
    assert "window_not_allowed" in res_blocked.suppressed_reason
    assert ctrl.actions == [SlideAction.NEXT]
