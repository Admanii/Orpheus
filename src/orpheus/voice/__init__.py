"""Offline voice-command spotting package for Orpheus."""

from orpheus.voice.base import VoiceCommandResult, VoiceModelError, VoiceRecognizer
from orpheus.voice.model_manager import (
    DEFAULT_VOSK_MODEL_NAME,
    download_vosk_model,
    is_vosk_installed,
    resolve_model_path,
)
from orpheus.voice.phrases import PhraseMatcher, build_grammar_json, normalize_transcript
from orpheus.voice.resample import StreamingPCM16Resampler
from orpheus.voice.vosk_recognizer import VoskVoiceRecognizer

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
