"""Optional click-through, non-focus-stealing status dot overlay."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading

from snapslide.core.events import EngineState

logger = logging.getLogger(__name__)

_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000

STATE_HEX_COLORS: dict[EngineState, str] = {
    EngineState.ARMED: "#22c55e",
    EngineState.DISARMED: "#f59e0b",
    EngineState.CALIBRATING: "#3b82f6",
    EngineState.COOLDOWN: "#06b6d4",
    EngineState.PENDING_DOUBLE: "#06b6d4",
    EngineState.FAULT: "#ef4444",
}


class StatusDotOverlay:
    """Tiny always-on-top corner indicator that never steals presentation focus."""

    def __init__(self, position: str = "top-right", size_px: int = 16) -> None:
        self._position = position
        self._size_px = size_px
        self._color = STATE_HEX_COLORS[EngineState.DISARMED]
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def set_state(self, state: EngineState, *, flash_hex: str | None = None) -> None:
        self._color = flash_hex or STATE_HEX_COLORS.get(state, "#94a3b8")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_tk, name="snapslide-overlay", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _apply_click_through(self, hwnd: int) -> None:
        if sys.platform != "win32":
            return
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
            user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style)
        except Exception as exc:
            logger.debug("Could not apply click-through overlay flags: %s", exc)

    def _run_tk(self) -> None:
        try:
            import tkinter as tk

            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            bg_key = "#010203"
            root.configure(bg=bg_key)
            if sys.platform == "win32":
                root.attributes("-transparentcolor", bg_key)

            s = self._size_px
            screen_w = root.winfo_screenwidth()
            screen_h = root.winfo_screenheight()
            margin = 16
            x = screen_w - s - margin if "right" in self._position else margin
            y = screen_h - s - margin if "bottom" in self._position else margin
            root.geometry(f"{s}x{s}+{x}+{y}")

            canvas = tk.Canvas(root, width=s, height=s, bg=bg_key, highlightthickness=0)
            canvas.pack()
            dot = canvas.create_oval(
                1, 1, s - 1, s - 1, fill=self._color, outline="#0f172a", width=1
            )
            root.update_idletasks()
            self._apply_click_through(int(root.winfo_id()))

            def _refresh() -> None:
                if self._stop_event.is_set():
                    root.destroy()
                    return
                canvas.itemconfig(dot, fill=self._color)
                root.after(80, _refresh)

            root.after(80, _refresh)
            root.mainloop()
        except Exception as exc:
            logger.debug("Overlay unavailable: %s", exc)
