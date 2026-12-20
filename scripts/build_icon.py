"""Generate the multi-resolution Windows icon (`packaging/snapslide.ico`)."""

from __future__ import annotations

from pathlib import Path

from snapslide.core.events import EngineState
from snapslide.ui.tray import render_state_icon

ROOT = Path(__file__).resolve().parents[1]
ICON_PATH = ROOT / "packaging" / "snapslide.ico"


def main() -> None:
    ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    base = render_state_icon(EngineState.ARMED, size=256)
    base.save(
        ICON_PATH,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Wrote {ICON_PATH}")


if __name__ == "__main__":
    main()
