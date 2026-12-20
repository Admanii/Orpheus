# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-dir specification for zero-setup SnapSlide desktop app (Windows x64).

Produces `dist/SnapSlide/SnapSlide.exe` (windowless system tray app) with:
- Audio capture (`sounddevice` / PortAudio)
- Multi-feature DSP snap detector (`numpy`, `scipy`)
- Offline Vosk voice command mode ("next" / "back") + bundled model
- Optional PowerPoint COM adapter (`pywin32`) with keyboard fallback
"""

from __future__ import annotations

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None

SPEC_DIR = Path(SPECPATH).resolve()
ICON_FILE = SPEC_DIR / "snapslide.ico"
VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"

binaries = []
binaries += collect_dynamic_libs("sounddevice")

datas = []
hiddenimports = [
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "pystray._win32",
    "scipy.signal",
    "scipy.special._ufuncs",
]

# Bundle Vosk runtime libraries and data files when available.
try:
    binaries += collect_dynamic_libs("vosk")
    datas += collect_data_files("vosk")
    hiddenimports.extend(["vosk", "cffi"])
except Exception:
    pass

# Bundle pywin32 COM modules when available for PowerPoint control.
try:
    import win32com  # noqa: F401

    hiddenimports.extend(["win32com", "win32com.client", "pythoncom", "pywintypes"])
except Exception:
    pass

# Bundle the offline Vosk English model so no download is needed on first run.
appdata = os.environ.get("APPDATA")
model_candidates = [SPEC_DIR / "models" / VOSK_MODEL_NAME]
if appdata:
    model_candidates.append(Path(appdata) / "snapslide" / "models" / VOSK_MODEL_NAME)

for candidate in model_candidates:
    if candidate.exists() and (candidate / "conf").exists():
        datas.append((str(candidate), f"models/{VOSK_MODEL_NAME}"))
        break

a = Analysis(
    [str(SPEC_DIR / "tray_entry.py")],
    pathex=[str(SPEC_DIR.parent / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "pytest", "mypy", "ruff"],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SnapSlide",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ICON_FILE) if ICON_FILE.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="SnapSlide",
)
