"""Structured rotating logging setup (privacy-safe: never logs raw audio)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from snapslide.core.config import get_default_log_dir

LOG_FILENAME = "snapslide.log"
MAX_BYTES = 5 * 1024 * 1024  # 5 MB
BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(
    *,
    level: str = "INFO",
    log_dir: Path | None = None,
    enable_file: bool = True,
    enable_console: bool = True,
) -> Path | None:
    """Configure root logger for SnapSlide with rotating file output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger("snapslide")
    root.setLevel(numeric_level)
    root.propagate = False

    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S")
    log_path: Path | None = None

    if enable_console:
        console = logging.StreamHandler()
        console.setLevel(numeric_level)
        console.setFormatter(formatter)
        root.addHandler(console)

    if enable_file:
        target_dir = log_dir or get_default_log_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        log_path = target_dir / LOG_FILENAME
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=MAX_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    return log_path
