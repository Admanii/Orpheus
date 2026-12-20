"""Module execution entry point: `python -m snapslide`."""

from __future__ import annotations

import sys

from snapslide.cli import main

if __name__ == "__main__":
    sys.exit(main())
