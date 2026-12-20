"""Windowed desktop entry point launching SnapSlide directly into tray mode."""

from __future__ import annotations

import sys

from snapslide.ui.tray import main

if __name__ == "__main__":
    sys.exit(main())
