"""Unit tests for UI helper utilities (hotkey normalization and tray icons)."""

from __future__ import annotations

import pytest

from snapslide.core.events import EngineState
from snapslide.ui.hotkeys import normalize_hotkey_for_pynput
from snapslide.ui.tray import render_state_icon


def test_normalize_hotkey_for_pynput() -> None:
    assert normalize_hotkey_for_pynput("ctrl+alt+s") == "<ctrl>+<alt>+s"
    assert normalize_hotkey_for_pynput("Control + Option + F8") == "<ctrl>+<alt>+<f8>"
    with pytest.raises(ValueError):
        normalize_hotkey_for_pynput("   ")


def test_render_state_icon_all_states() -> None:
    for state in EngineState:
        img = render_state_icon(state, size=32)
        assert img.size == (32, 32)
        assert img.mode == "RGBA"
