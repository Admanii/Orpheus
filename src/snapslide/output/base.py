"""Slide controller protocol implemented by all output backends."""

from __future__ import annotations

from typing import Protocol

from snapslide.core.events import SlideAction


class SlideController(Protocol):
    """Interface for sending slide navigation commands."""

    @property
    def name(self) -> str:
        """Short backend identifier."""
        ...

    def send(self, action: SlideAction) -> bool:
        """Execute a slide action. Return True on success."""
        ...

    def close(self) -> None:
        """Release any backend resources."""
        ...
