"""Module execution entry point: `python -m orpheus`."""

from __future__ import annotations

import sys

from orpheus.cli import main

if __name__ == "__main__":
    sys.exit(main())
