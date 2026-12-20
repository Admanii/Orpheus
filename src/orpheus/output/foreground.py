"""Foreground window inspection for optional allowlist gating."""

from __future__ import annotations

import ctypes
import sys


def get_foreground_window_title() -> str:
    """Return the active window title on Windows, or empty string otherwise."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return ""


def is_window_allowed(title: str, allowlist: list[str]) -> bool:
    """Return True if allowlist is empty or any token matches `title` case-insensitively."""
    if not allowlist:
        return True
    lowered = title.lower()
    return any(token.strip().lower() in lowered for token in allowlist if token.strip())
