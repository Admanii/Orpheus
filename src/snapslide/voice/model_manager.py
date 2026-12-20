"""Vosk model discovery, availability checks, and opt-in download helper."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from snapslide.core.config import get_app_data_dir

DEFAULT_VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
DEFAULT_VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{DEFAULT_VOSK_MODEL_NAME}.zip"


def is_vosk_installed() -> bool:
    """Return True if the optional `vosk` package can be imported."""
    return importlib.util.find_spec("vosk") is not None


def get_default_models_dir() -> Path:
    """Return default directory for local offline speech models."""
    return get_app_data_dir() / "models"


def resolve_model_path(configured_path: str | None = None) -> Path:
    """Resolve the active Vosk model directory path.

    Precedence:
    1. Explicit `configured_path` from config/CLI.
    2. Bundled model inside a frozen PyInstaller executable (`_MEIPASS` or exe dir).
    3. User data directory (`%APPDATA%/snapslide/models/...`).
    """
    if configured_path:
        return Path(configured_path).expanduser()

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        candidates = []
        if meipass:
            candidates.append(Path(meipass) / "models" / DEFAULT_VOSK_MODEL_NAME)
        candidates.append(
            Path(sys.executable).resolve().parent / "models" / DEFAULT_VOSK_MODEL_NAME
        )
        for bundled in candidates:
            if bundled.exists() and (bundled / "conf").exists():
                return bundled

    return get_default_models_dir() / DEFAULT_VOSK_MODEL_NAME


def download_vosk_model(
    target_dir: Path | None = None,
    *,
    model_url: str = DEFAULT_VOSK_MODEL_URL,
    model_name: str = DEFAULT_VOSK_MODEL_NAME,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download and extract the offline Vosk English model (explicit opt-in only).

    This is only called by `snapslide voice-setup`; runtime recognition never
    accesses the network.
    """
    models_root = target_dir or get_default_models_dir()
    models_root.mkdir(parents=True, exist_ok=True)
    dest = models_root / model_name
    if dest.exists() and (dest / "conf").exists():
        if progress_cb:
            progress_cb(f"Model already present at {dest}")
        return dest

    with tempfile.TemporaryDirectory(dir=models_root, prefix=".vosk-dl-") as tmp_dir:
        zip_path = Path(tmp_dir) / f"{model_name}.zip"
        if progress_cb:
            progress_cb(f"Downloading {model_url} ...")
        urllib.request.urlretrieve(model_url, zip_path)

        if progress_cb:
            progress_cb("Extracting model archive ...")
        extract_root = Path(tmp_dir) / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Guard against zip-slip paths.
            for member in zf.namelist():
                resolved = (extract_root / member).resolve()
                if not str(resolved).startswith(str(extract_root.resolve())):
                    raise ValueError(f"Unsafe archive entry: {member}")
            zf.extractall(extract_root)

        extracted_model = extract_root / model_name
        if not extracted_model.exists():
            # Fallback if archive uses a different top-level folder name.
            subdirs = [p for p in extract_root.iterdir() if p.is_dir()]
            if len(subdirs) != 1:
                raise RuntimeError("Unexpected Vosk model archive structure.")
            extracted_model = subdirs[0]

        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(extracted_model), str(dest))

    if progress_cb:
        progress_cb(f"Installed Vosk model at {dest}")
    return dest
