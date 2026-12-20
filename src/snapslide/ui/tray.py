"""System tray application (`snapslide-tray`) with programmatic state icons."""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from snapslide.audio.device import list_input_devices
from snapslide.core.config import (
    AppConfig,
    GestureMode,
    InputMode,
    OutputBackend,
    SensitivityPreset,
    apply_sensitivity_preset,
    get_app_data_dir,
    get_default_log_dir,
    load_config,
    save_config,
)
from snapslide.core.engine import SnapSlideEngine
from snapslide.core.events import (
    ActionTriggered,
    AppEvent,
    EngineState,
    FaultOccurred,
    StateChanged,
)
from snapslide.core.logging_setup import configure_logging
from snapslide.core.single_instance import AlreadyRunningError, SingleInstanceGuard
from snapslide.ui.hotkeys import GlobalHotkeyManager
from snapslide.ui.overlay import StatusDotOverlay

logger = logging.getLogger(__name__)

STATE_RGB_COLORS: dict[EngineState, tuple[int, int, int]] = {
    EngineState.ARMED: (34, 197, 94),
    EngineState.DISARMED: (245, 158, 11),
    EngineState.CALIBRATING: (59, 130, 246),
    EngineState.COOLDOWN: (6, 182, 212),
    EngineState.PENDING_DOUBLE: (6, 182, 212),
    EngineState.FAULT: (239, 68, 68),
}


def render_state_icon(
    state: EngineState,
    *,
    size: int = 64,
    override_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Generate a crisp circular tray icon without external image assets."""
    rgb = override_rgb or STATE_RGB_COLORS.get(state, (148, 163, 184))
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = max(2, size // 16)
    draw.ellipse(
        (pad, pad, size - pad, size - pad),
        fill=(*rgb, 255),
        outline=(15, 23, 42, 255),
        width=max(2, size // 18),
    )
    inner = size // 3
    draw.ellipse((inner, inner, size - inner, size - inner), fill=(255, 255, 255, 210))
    return img


def _open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class SnapSlideTrayApp:
    """Coordinates engine, system tray menu, global hotkey, and optional overlay."""

    def __init__(self, config_path: Path | None = None) -> None:
        self._config_path = config_path
        config, warning = load_config(config_path)
        self._config = config
        self._startup_warning = warning

        self._engine = SnapSlideEngine(config)
        self._engine.add_listener(self._on_event)

        self._hotkeys = GlobalHotkeyManager(config.ui.toggle_hotkey, self._engine.toggle_armed)
        self._overlay: StatusDotOverlay | None = (
            StatusDotOverlay(config.ui.overlay_position) if config.ui.show_overlay_dot else None
        )
        self._icon: Any = None
        self._flash_timer: threading.Timer | None = None

    def _set_visual_state(self, state: EngineState, *, flash: bool = False) -> None:
        rgb = (6, 182, 212) if flash else None
        if self._icon is not None:
            with contextlib.suppress(Exception):
                self._icon.icon = render_state_icon(state, override_rgb=rgb)
                self._icon.title = f"SnapSlide ({state.value})"
        if self._overlay is not None:
            self._overlay.set_state(state, flash_hex="#06b6d4" if flash else None)

    def _on_event(self, event: AppEvent) -> None:
        if isinstance(event, StateChanged):
            self._set_visual_state(event.current)
        elif isinstance(event, FaultOccurred) and self._icon is not None:
            with contextlib.suppress(Exception):
                self._icon.notify(event.message, f"SnapSlide Fault ({event.component})")
        elif isinstance(event, ActionTriggered) and event.executed:
            self._set_visual_state(self._engine.state, flash=True)
            if self._flash_timer is not None:
                self._flash_timer.cancel()
            self._flash_timer = threading.Timer(
                0.25,
                lambda: self._set_visual_state(self._engine.state),
            )
            self._flash_timer.daemon = True
            self._flash_timer.start()

    def _save_and_apply(self, new_cfg: AppConfig, *, reopen_stream: bool = False) -> None:
        self._config = new_cfg
        self._engine.update_config(new_cfg, reopen_stream=reopen_stream)
        try:
            save_config(new_cfg, self._config_path)
        except OSError as exc:
            logger.error("Failed to save config: %s", exc)

    def _build_menu(self) -> Any:
        import pystray

        def _toggle_arm(_icon: Any, _item: Any) -> None:
            self._engine.toggle_armed()

        def _set_input_mode(input_mode: InputMode) -> Callable[[Any, Any], None]:
            def _handler(_icon: Any, _item: Any) -> None:
                cfg = self._config.model_copy(
                    update={
                        "control": self._config.control.model_copy(
                            update={"input_mode": input_mode}
                        )
                    }
                )
                self._save_and_apply(cfg)

            return _handler

        def _set_mode(mode: GestureMode) -> Callable[[Any, Any], None]:
            def _handler(_icon: Any, _item: Any) -> None:
                cfg = self._config.model_copy(
                    update={
                        "control": self._config.control.model_copy(update={"gesture_mode": mode})
                    }
                )
                self._save_and_apply(cfg)

            return _handler

        def _set_backend(backend: OutputBackend) -> Callable[[Any, Any], None]:
            def _handler(_icon: Any, _item: Any) -> None:
                cfg = self._config.model_copy(
                    update={
                        "control": self._config.control.model_copy(
                            update={"output_backend": backend}
                        )
                    }
                )
                self._config = cfg
                self._engine.set_output_backend(backend)
                try:
                    save_config(cfg, self._config_path)
                except OSError as exc:
                    logger.error("Failed to save config: %s", exc)

            return _handler

        def _set_sensitivity(preset: SensitivityPreset) -> Callable[[Any, Any], None]:
            def _handler(_icon: Any, _item: Any) -> None:
                det = apply_sensitivity_preset(self._config.detector, preset)
                cfg = self._config.model_copy(
                    update={
                        "detector": det,
                        "ui": self._config.ui.model_copy(update={"sensitivity_preset": preset}),
                    }
                )
                self._save_and_apply(cfg)

            return _handler

        def _select_device(device_name: str | None) -> Callable[[Any, Any], None]:
            def _handler(_icon: Any, _item: Any) -> None:
                cfg = self._config.model_copy(
                    update={"audio": self._config.audio.model_copy(update={"device": device_name})}
                )
                self._save_and_apply(cfg, reopen_stream=True)

            return _handler

        def _toggle_overlay(_icon: Any, _item: Any) -> None:
            enabled = not self._config.ui.show_overlay_dot
            cfg = self._config.model_copy(
                update={"ui": self._config.ui.model_copy(update={"show_overlay_dot": enabled})}
            )
            self._save_and_apply(cfg)
            if enabled:
                if self._overlay is None:
                    self._overlay = StatusDotOverlay(cfg.ui.overlay_position)
                self._overlay.set_state(self._engine.state)
                self._overlay.start()
            elif self._overlay is not None:
                self._overlay.stop()
                self._overlay = None

        def _quit(icon: Any, _item: Any) -> None:
            self.shutdown()
            icon.stop()

        device_items = [
            pystray.MenuItem(
                "System Default",
                _select_device(None),
                checked=lambda _item: self._config.audio.device is None,
                radio=True,
            )
        ]
        try:
            for dev in list_input_devices():
                name = dev.name
                device_items.append(
                    pystray.MenuItem(
                        f"[{dev.index}] {name}",
                        _select_device(name),
                        checked=lambda _item, n=name: self._config.audio.device == n,
                        radio=True,
                    )
                )
        except Exception:
            pass

        return pystray.Menu(
            pystray.MenuItem(
                lambda _item: (
                    "Pause Listening"
                    if self._engine.state == EngineState.ARMED
                    else "Arm Listening"
                ),
                _toggle_arm,
                default=True,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Input Mode",
                pystray.Menu(
                    pystray.MenuItem(
                        "Snaps Only",
                        _set_input_mode(InputMode.SNAP),
                        checked=lambda _i: self._config.control.input_mode == InputMode.SNAP,
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Voice Commands (Next/Back)",
                        _set_input_mode(InputMode.VOICE),
                        checked=lambda _i: self._config.control.input_mode == InputMode.VOICE,
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Hybrid (Snaps + Voice)",
                        _set_input_mode(InputMode.HYBRID),
                        checked=lambda _i: self._config.control.input_mode == InputMode.HYBRID,
                        radio=True,
                    ),
                ),
            ),
            pystray.MenuItem(
                "Gesture Mode",
                pystray.Menu(
                    pystray.MenuItem(
                        "Single Snap (Next, <35ms)",
                        _set_mode(GestureMode.SINGLE_ONLY),
                        checked=lambda _i: (
                            self._config.control.gesture_mode == GestureMode.SINGLE_ONLY
                        ),
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Single + Double (Next/Prev)",
                        _set_mode(GestureMode.SINGLE_AND_DOUBLE),
                        checked=lambda _i: (
                            self._config.control.gesture_mode == GestureMode.SINGLE_AND_DOUBLE
                        ),
                        radio=True,
                    ),
                ),
            ),
            pystray.MenuItem(
                "Output Backend",
                pystray.Menu(
                    pystray.MenuItem(
                        "Keyboard (Universal)",
                        _set_backend(OutputBackend.KEYBOARD),
                        checked=lambda _i: (
                            self._config.control.output_backend == OutputBackend.KEYBOARD
                        ),
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "PowerPoint COM",
                        _set_backend(OutputBackend.POWERPOINT_COM),
                        checked=lambda _i: (
                            self._config.control.output_backend == OutputBackend.POWERPOINT_COM
                        ),
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Dry Run (Log Only)",
                        _set_backend(OutputBackend.DRY_RUN),
                        checked=lambda _i: (
                            self._config.control.output_backend == OutputBackend.DRY_RUN
                        ),
                        radio=True,
                    ),
                ),
            ),
            pystray.MenuItem(
                "Sensitivity",
                pystray.Menu(
                    pystray.MenuItem(
                        "Low (Strict)",
                        _set_sensitivity(SensitivityPreset.LOW),
                        checked=lambda _i: (
                            self._config.ui.sensitivity_preset == SensitivityPreset.LOW
                        ),
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Medium (Default)",
                        _set_sensitivity(SensitivityPreset.MEDIUM),
                        checked=lambda _i: (
                            self._config.ui.sensitivity_preset == SensitivityPreset.MEDIUM
                        ),
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "High (Sensitive)",
                        _set_sensitivity(SensitivityPreset.HIGH),
                        checked=lambda _i: (
                            self._config.ui.sensitivity_preset == SensitivityPreset.HIGH
                        ),
                        radio=True,
                    ),
                ),
            ),
            pystray.MenuItem("Microphone", pystray.Menu(*device_items)),
            pystray.MenuItem(
                "Show Status Dot Overlay",
                _toggle_overlay,
                checked=lambda _i: self._config.ui.show_overlay_dot,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Open Config Folder", lambda _i, _m: _open_folder(get_app_data_dir())),
            pystray.MenuItem(
                "Open Logs Folder", lambda _i, _m: _open_folder(get_default_log_dir())
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", _quit),
        )

    def run(self) -> int:
        import pystray

        self._engine.start()
        hotkey_ok = self._hotkeys.start()
        if self._overlay is not None:
            self._overlay.set_state(self._engine.state)
            self._overlay.start()

        icon = pystray.Icon(
            "snapslide",
            icon=render_state_icon(self._engine.state),
            title=f"SnapSlide ({self._engine.state.value})",
            menu=self._build_menu(),
        )
        self._icon = icon

        def _post_setup(tray_icon: Any) -> None:
            tray_icon.visible = True
            if self._startup_warning:
                with contextlib.suppress(Exception):
                    tray_icon.notify(self._startup_warning, "SnapSlide Config Reset")
            elif not hotkey_ok and self._hotkeys.error:
                with contextlib.suppress(Exception):
                    tray_icon.notify(self._hotkeys.error, "SnapSlide Hotkey Warning")
            else:
                with contextlib.suppress(Exception):
                    mode = self._config.control.input_mode.value
                    hotkey = self._config.ui.toggle_hotkey
                    tray_icon.notify(
                        f"Mode: {mode}. Say 'next'/'back' or snap. Press {hotkey} to pause.",
                        "SnapSlide is running",
                    )

        try:
            icon.run(setup=_post_setup)
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        if self._flash_timer is not None:
            self._flash_timer.cancel()
        self._hotkeys.stop()
        if self._overlay is not None:
            self._overlay.stop()
        self._engine.stop()
        time.sleep(0.05)


def main() -> int:
    configure_logging(enable_console=False)
    guard = SingleInstanceGuard()
    try:
        with guard:
            app = SnapSlideTrayApp()
            return app.run()
    except AlreadyRunningError:
        logger.warning("SnapSlide tray is already running.")
        if sys.platform == "win32":
            with contextlib.suppress(Exception):
                import ctypes

                ctypes.windll.user32.MessageBoxW(
                    0,
                    "SnapSlide is already running in the system tray (bottom-right notification area).",
                    "SnapSlide",
                    0x40,  # MB_ICONINFORMATION
                )
        return 1
