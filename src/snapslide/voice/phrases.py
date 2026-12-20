"""Pure phrase normalization, grammar generation, and utterance matching."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from snapslide.core.events import SlideAction

_NON_WORD_RE = re.compile(r"[^\w\s']+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_transcript(text: str) -> str:
    """Normalize ASR transcript text to lowercase single-spaced words."""
    cleaned = _NON_WORD_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def build_grammar_json(next_phrases: Sequence[str], previous_phrases: Sequence[str]) -> str:
    """Build a Vosk grammar JSON array containing target phrases plus `[unk]`."""
    seen: list[str] = []
    for raw in (*next_phrases, *previous_phrases):
        norm = normalize_transcript(raw)
        if norm and norm not in seen:
            seen.append(norm)
    seen.append("[unk]")
    return json.dumps(seen)


class PhraseMatcher:
    """Matches normalized transcripts against configured slide-navigation phrases."""

    def __init__(
        self,
        next_phrases: Sequence[str],
        previous_phrases: Sequence[str],
        *,
        require_exact: bool = True,
    ) -> None:
        self._require_exact = require_exact
        norm_next = [normalize_transcript(p) for p in next_phrases if normalize_transcript(p)]
        norm_prev = [normalize_transcript(p) for p in previous_phrases if normalize_transcript(p)]
        self._next_set = frozenset(norm_next)
        self._prev_set = frozenset(norm_prev)

        # Longest phrases first so specific phrases win over shorter substrings.
        ordered: list[tuple[str, SlideAction, re.Pattern[str]]] = []
        for phrase in sorted(norm_next, key=len, reverse=True):
            ordered.append((phrase, SlideAction.NEXT, re.compile(rf"\b{re.escape(phrase)}\b")))
        for phrase in sorted(norm_prev, key=len, reverse=True):
            ordered.append((phrase, SlideAction.PREVIOUS, re.compile(rf"\b{re.escape(phrase)}\b")))
        self._patterns = tuple(ordered)

        self._last_partial_action: SlideAction | None = None
        self._last_partial_phrase: str | None = None
        self._emitted_for_current_utterance = False

    def reset(self) -> None:
        """Clear deduplication state for the current utterance."""
        self._last_partial_action = None
        self._last_partial_phrase = None
        self._emitted_for_current_utterance = False

    def match_text(self, text: str) -> tuple[str, SlideAction] | None:
        """Match raw transcript text without updating partial/final dedupe state."""
        norm = normalize_transcript(text)
        if not norm:
            return None

        if self._require_exact:
            if norm in self._next_set:
                return norm, SlideAction.NEXT
            if norm in self._prev_set:
                return norm, SlideAction.PREVIOUS
            return None

        for phrase, action, pattern in self._patterns:
            if pattern.search(norm):
                return phrase, action
        return None

    def match_partial(self, text: str) -> tuple[str, SlideAction] | None:
        """Match a streaming partial result, suppressing duplicates within one utterance."""
        matched = self.match_text(text)
        if matched is None:
            return None
        phrase, action = matched
        if (
            self._emitted_for_current_utterance
            and self._last_partial_action == action
            and self._last_partial_phrase == phrase
        ):
            return None
        self._last_partial_action = action
        self._last_partial_phrase = phrase
        self._emitted_for_current_utterance = True
        return matched

    def match_final(self, text: str) -> tuple[str, SlideAction] | None:
        """Match a finalized utterance, avoiding double-firing if partial already fired."""
        matched = self.match_text(text)
        already_emitted = self._emitted_for_current_utterance
        prev_action = self._last_partial_action
        prev_phrase = self._last_partial_phrase
        self.reset()

        if matched is None:
            return None
        phrase, action = matched
        if already_emitted and prev_action == action and prev_phrase == phrase:
            return None
        return matched
