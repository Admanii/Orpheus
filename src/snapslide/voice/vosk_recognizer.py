"""Grammar-constrained offline Vosk speech command recognizer."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import numpy.typing as npt

from snapslide.core.config import VoiceConfig
from snapslide.voice.base import VoiceCommandResult, VoiceModelError
from snapslide.voice.model_manager import resolve_model_path
from snapslide.voice.phrases import PhraseMatcher, build_grammar_json
from snapslide.voice.resample import TARGET_SAMPLE_RATE, StreamingPCM16Resampler

logger = logging.getLogger(__name__)


class VoskVoiceRecognizer:
    """Offline grammar-constrained command spotter powered by Vosk.

    `vosk` is imported lazily so installations without the `[voice]` extra
    incur zero startup cost.
    """

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self._config = config or VoiceConfig()
        self._model_path = resolve_model_path(self._config.model_path)
        self._resampler = StreamingPCM16Resampler(target_rate=TARGET_SAMPLE_RATE)
        self._matcher = PhraseMatcher(
            self._config.next_phrases,
            self._config.previous_phrases,
            require_exact=self._config.require_exact_phrase,
        )
        self._grammar_json = build_grammar_json(
            self._config.next_phrases,
            self._config.previous_phrases,
        )
        self._model: Any = None
        self._recognizer: Any = None
        self._speech_active = False

    def _ensure_loaded(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer

        try:
            import vosk
        except ImportError as exc:
            raise VoiceModelError(
                "Optional dependency 'vosk' is not installed. Run: pip install -e \".[voice]\""
            ) from exc

        if not self._model_path.exists():
            raise VoiceModelError(
                f"Vosk model not found at '{self._model_path}'. "
                "Run `snapslide voice-setup` to download it or set [voice].model_path in config.toml."
            )

        vosk.SetLogLevel(-1)
        try:
            self._model = vosk.Model(str(self._model_path))
            rec = vosk.KaldiRecognizer(self._model, TARGET_SAMPLE_RATE, self._grammar_json)
            rec.SetWords(True)
            self._recognizer = rec
        except Exception as exc:
            raise VoiceModelError(
                f"Failed to load Vosk model from '{self._model_path}': {exc}"
            ) from exc

        logger.info(
            "Vosk voice recognizer loaded: model='%s' grammar=%s",
            self._model_path,
            self._grammar_json,
        )
        return self._recognizer

    def warm_up(self) -> None:
        """Eagerly load and validate the Vosk model before entering the worker loop."""
        self._ensure_loaded()

    @staticmethod
    def _extract_confidence(payload: dict[str, Any]) -> float | None:
        words = payload.get("result")
        if not isinstance(words, list) or not words:
            return None
        confs = [float(w["conf"]) for w in words if isinstance(w, dict) and "conf" in w]
        if not confs:
            return None
        return sum(confs) / len(confs)

    def process_chunk(
        self,
        chunk: npt.NDArray[np.float32],
        sample_rate: int,
        timestamp_ns: int,
    ) -> list[VoiceCommandResult]:
        if chunk.size == 0:
            return []

        rec = self._ensure_loaded()

        # Skip pure silence chunks once the current utterance is closed to save CPU.
        if self._config.min_rms_gate > 0.0:
            rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
            if rms < self._config.min_rms_gate and not self._speech_active:
                return []
            if rms >= self._config.min_rms_gate:
                self._speech_active = True

        pcm_bytes = self._resampler.process(chunk, sample_rate)
        if not pcm_bytes:
            return []

        results: list[VoiceCommandResult] = []
        if rec.AcceptWaveform(pcm_bytes):
            payload = json.loads(rec.Result())
            text = str(payload.get("text", ""))
            self._speech_active = False
            matched = self._matcher.match_final(text)
            if matched is not None:
                phrase, action = matched
                results.append(
                    VoiceCommandResult(
                        timestamp_ns=timestamp_ns,
                        phrase=phrase,
                        action=action,
                        confidence=self._extract_confidence(payload),
                        is_partial=False,
                    )
                )
        elif self._config.trigger_on_partial:
            payload = json.loads(rec.PartialResult())
            partial_text = str(payload.get("partial", ""))
            matched = self._matcher.match_partial(partial_text)
            if matched is not None:
                phrase, action = matched
                results.append(
                    VoiceCommandResult(
                        timestamp_ns=timestamp_ns,
                        phrase=phrase,
                        action=action,
                        confidence=None,
                        is_partial=True,
                    )
                )

        return results

    def reset(self) -> None:
        self._resampler.reset()
        self._matcher.reset()
        self._speech_active = False
        if self._recognizer is not None:
            try:
                self._recognizer.Reset()
            except Exception as exc:
                logger.debug("Vosk reset error: %s", exc)

    def close(self) -> None:
        self._recognizer = None
        self._model = None
        self._speech_active = False
