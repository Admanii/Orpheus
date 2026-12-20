"""Optional PowerPoint COM controller (`[powerpoint]` extra, Windows only)."""

from __future__ import annotations

import logging
import sys

from snapslide.core.events import SlideAction
from snapslide.output.base import SlideController

logger = logging.getLogger(__name__)


class PowerPointCOMController:
    """Controls an active PowerPoint slideshow even when unfocused.

    Falls back to `fallback` (typically `KeyboardController`) if `pywin32` is
    absent, no PowerPoint slideshow is active, or a COM RPC error occurs.
    """

    def __init__(self, fallback: SlideController | None = None) -> None:
        self._fallback = fallback

    @property
    def name(self) -> str:
        return "powerpoint_com"

    def send(self, action: SlideAction) -> bool:
        if sys.platform == "win32":
            try:
                import pythoncom
                import win32com.client

                pythoncom.CoInitialize()
                try:
                    ppt = win32com.client.GetActiveObject("PowerPoint.Application")
                    if ppt.SlideShowWindows.Count >= 1:
                        view = ppt.SlideShowWindows(1).View
                        if action == SlideAction.NEXT:
                            view.Next()
                        else:
                            view.Previous()
                        return True
                    logger.debug("No active PowerPoint SlideShowWindow; using fallback.")
                finally:
                    pythoncom.CoUninitialize()
            except ImportError:
                logger.warning(
                    "pywin32 not installed; install `snapslide[powerpoint]`. Using fallback."
                )
            except Exception as exc:
                logger.warning("PowerPoint COM error (%s); using fallback.", exc)

        if self._fallback is not None:
            return self._fallback.send(action)
        return False

    def close(self) -> None:
        if self._fallback is not None:
            self._fallback.close()
