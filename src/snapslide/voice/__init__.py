"""Offline voice-command spotting package for SnapSlide."""

from snapslide.voice.base import VoiceCommandResult, VoiceModelError, VoiceRecognizer
from snapslide.voice.model_manager import (
    DEFAULT_VOSK_MODEL_NAME,
    download_vosk_model,
    is_vosk_installed,
    resolve_model_path,
)
from snapslide.voice.phrases import PhraseMatcher, build_grammar_json, normalize_transcript
from snapslide.voice.resample import StreamingPCM16Resampler
from snapslide.voice.vosk_recognizer import VoskVoiceRecognizer

__all__ = [
    "DEFAULT_VOSK_MODEL_NAME",
    "PhraseMatcher",
    "StreamingPCM16Resampler",
    "VoiceCommandResult",
    "VoiceModelError",
    "VoiceRecognizer",
    "VoskVoiceRecognizer",
    "build_grammar_json",
    "download_vosk_model",
    "is_vosk_installed",
    "normalize_transcript",
    "resolve_model_path",
]
