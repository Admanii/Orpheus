"""Unit tests for frozen and default Vosk model path resolution."""

from __future__ import annotations

import sys
from pathlib import Path

from snapslide.voice.model_manager import DEFAULT_VOSK_MODEL_NAME, resolve_model_path


def test_resolve_model_path_explicit(tmp_path: Path) -> None:
    custom = tmp_path / "custom-model"
    assert resolve_model_path(str(custom)) == custom


def test_resolve_model_path_prefers_frozen_bundle(tmp_path: Path, monkeypatch) -> None:
    bundled = tmp_path / "models" / DEFAULT_VOSK_MODEL_NAME
    (bundled / "conf").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert resolve_model_path() == bundled
