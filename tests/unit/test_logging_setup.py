"""Unit tests for rotating file logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

from snapslide.core.logging_setup import configure_logging


def test_configure_logging_creates_rotating_file(tmp_path: Path) -> None:
    log_path = configure_logging(
        level="DEBUG", log_dir=tmp_path, enable_console=False, enable_file=True
    )
    assert log_path is not None
    logger = logging.getLogger("snapslide.test_logging")
    logger.info("hello snapslide")
    assert log_path.exists()
    assert "hello snapslide" in log_path.read_text(encoding="utf-8")

    # Clean up handlers so tmp_path unlocks cleanly on Windows.
    root = logging.getLogger("snapslide")
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
