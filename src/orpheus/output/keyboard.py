"""Win32 SendInput keyboard injector (scan-code safe) with pynput fallback."""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from typing import Any

from orpheus.core.events import SlideAction

logger = logging.getLogger(__name__)

_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_VK_LEFT = 0x25
_VK_RIGHT = 0x27
_MAPVK_VK_TO_VSC = 0


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [
        ("ki", _KEYBDINPUT),
        ("mi", _MOUSEINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _InputUnion),
    ]


def _send_win32_arrow(vk_code: int) -> bool:
    if sys.platform != "win32":
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    scan_code = int(user32.MapVirtualKeyW(vk_code, _MAPVK_VK_TO_VSC))

    def _make_input(flags: int) -> _INPUT:
        inp = _INPUT()
        inp.type = _INPUT_KEYBOARD
        inp.union.ki = _KEYBDINPUT(
            wVk=vk_code,
            wScan=scan_code,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
        return inp

    down = _make_input(_KEYEVENTF_EXTENDEDKEY)
    up = _make_input(_KEYEVENTF_EXTENDEDKEY | _KEYEVENTF_KEYUP)
    sent_down = user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
    sent_up = 0
    try:
        return bool(sent_down == 1)
    finally:
        # Always emit key-up to avoid stuck arrow keys.
        sent_up = user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
        if sent_down == 1 and sent_up != 1:
            logger.warning(
                "Key-up SendInput returned %d (err=%d)", sent_up, ctypes.get_last_error()
            )


class KeyboardController:
    """Injects Right/Left arrow keys for PowerPoint, Google Slides, and PDFs."""

    def __init__(self) -> None:
        self._pynput_controller: Any = None

    @property
    def name(self) -> str:
        return "keyboard"

    def _send_pynput(self, action: SlideAction) -> bool:
        try:
            from pynput.keyboard import Controller, Key

            controller = self._pynput_controller
            if controller is None:
                controller = Controller()
                self._pynput_controller = controller
            key = Key.right if action == SlideAction.NEXT else Key.left
            controller.press(key)
            try:
                return True
            finally:
                controller.release(key)
        except Exception as exc:
            logger.error("pynput keypress failed for %s: %s", action.value, exc)
            return False

    def send(self, action: SlideAction) -> bool:
        if sys.platform == "win32":
            vk = _VK_RIGHT if action == SlideAction.NEXT else _VK_LEFT
            try:
                if _send_win32_arrow(vk):
                    return True
                logger.warning("Win32 SendInput failed; falling back to pynput.")
            except Exception as exc:
                logger.warning("Win32 SendInput error (%s); falling back to pynput.", exc)
        return self._send_pynput(action)

    def close(self) -> None:
        self._pynput_controller = None
