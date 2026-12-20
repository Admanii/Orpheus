"""Windowed desktop entry point launching Orpheus directly into tray mode."""

from __future__ import annotations

import sys

from orpheus.ui.tray import main

if __name__ == "__main__":
    sys.exit(main())
