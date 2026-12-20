"""Maps resolved slide actions to output controllers with allowlist gating."""

from __future__ import annotations

import logging
from collections.abc import Callable

from snapslide.core.config import ControlConfig, OutputBackend
from snapslide.core.events import ActionTriggered
from snapslide.output.base import SlideController
from snapslide.output.dry_run import DryRunController
from snapslide.output.foreground import get_foreground_window_title, is_window_allowed
from snapslide.output.keyboard import KeyboardController
from snapslide.output.powerpoint_com import PowerPointCOMController

logger = logging.getLogger(__name__)


def build_controller(backend: OutputBackend) -> SlideController:
    """Instantiate the configured slide output backend."""
    if backend == OutputBackend.DRY_RUN:
        return DryRunController()
    if backend == OutputBackend.POWERPOINT_COM:
        return PowerPointCOMController(fallback=KeyboardController())
    return KeyboardController()


class GestureMapper:
    """Executes `ActionTriggered` events against the active `SlideController`."""

    def __init__(
        self,
        controller: SlideController,
        config: ControlConfig | None = None,
        *,
        window_title_provider: Callable[[], str] = get_foreground_window_title,
    ) -> None:
        self._controller = controller
        self._config = config or ControlConfig()
        self._window_title_provider = window_title_provider

    @property
    def controller(self) -> SlideController:
        return self._controller

    def set_controller(self, controller: SlideController) -> None:
        old = self._controller
        self._controller = controller
        if old is not controller:
            old.close()

    def update_config(self, config: ControlConfig) -> None:
        self._config = config

    def dispatch(self, event: ActionTriggered) -> ActionTriggered:
        """Execute a resolved action if allowed by the foreground allowlist."""
        if self._config.foreground_allowlist:
            title = self._window_title_provider()
            if not is_window_allowed(title, self._config.foreground_allowlist):
                logger.info(
                    "Suppressed %s (foreground window '%s' not in allowlist)",
                    event.action.value,
                    title,
                )
                return ActionTriggered(
                    timestamp_ns=event.timestamp_ns,
                    action=event.action,
                    executed=False,
                    latency_ms=event.latency_ms,
                    backend=self._controller.name,
                    suppressed_reason=f"window_not_allowed:{title}",
                )

        ok = self._controller.send(event.action)
        return ActionTriggered(
            timestamp_ns=event.timestamp_ns,
            action=event.action,
            executed=ok,
            latency_ms=event.latency_ms,
            backend=self._controller.name,
            suppressed_reason="" if ok else "backend_failed",
        )

    def close(self) -> None:
        self._controller.close()
