"""No-op dry-run slide controller for calibration, testing, and eval."""

from __future__ import annotations

import logging

from snapslide.core.events import SlideAction

logger = logging.getLogger(__name__)


class DryRunController:
    """Records slide actions without injecting keypresses."""

    def __init__(self) -> None:
        self.actions: list[SlideAction] = []

    @property
    def name(self) -> str:
        return "dry_run"

    def send(self, action: SlideAction) -> bool:
        self.actions.append(action)
        logger.info("[DRY-RUN] Slide action: %s", action.value.upper())
        return True

    def close(self) -> None:
        return None
