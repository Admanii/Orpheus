"""Global hotkey registration with graceful conflict handling."""

from __future__ import annotations

import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)


def normalize_hotkey_for_pynput(hotkey: str) -> str:
    """Convert user-friendly hotkey string (e.g. `ctrl+alt+s`) to pynput syntax."""
    tokens = [tok.strip().lower() for tok in hotkey.split("+") if tok.strip()]
    if not tokens:
        raise ValueError("Hotkey cannot be empty")
    mapped: list[str] = []
    for tok in tokens:
        if len(tok) == 1:
            mapped.append(tok)
        else:
            alias = {
                "control": "ctrl",
                "ctl": "ctrl",
                "option": "alt",
                "win": "cmd",
                "super": "cmd",
            }.get(tok, tok)
            mapped.append(f"<{alias}>")
    return "+".join(mapped)


class GlobalHotkeyManager:
    """Registers a system-wide toggle hotkey without crashing on conflicts."""

    def __init__(self, hotkey: str, callback: Callable[[], None]) -> None:
        self._raw_hotkey = hotkey
        self._callback = callback
        self._listener = None
        self._registered = False
        self._error: str | None = None

    @property
    def registered(self) -> bool:
        return self._registered

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> bool:
        """Attempt to register the global hotkey. Returns True on success."""
        try:
            pynput_combo = normalize_hotkey_for_pynput(self._raw_hotkey)
            from pynput import keyboard

            listener = keyboard.GlobalHotKeys({pynput_combo: self._callback})
            listener.start()
            self._listener = listener
            self._registered = True
            self._error = None
            logger.info("Registered global hotkey: %s", self._raw_hotkey)
            return True
        except Exception as exc:
            self._registered = False
            self._error = f"Could not register global hotkey '{self._raw_hotkey}': {exc}"
            logger.warning(self._error)
            return False

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        self._registered = False
        if listener is None:
            return
        try:
            listener.stop()
        except Exception as exc:
            logger.debug("Error stopping hotkey listener: %s", exc)
